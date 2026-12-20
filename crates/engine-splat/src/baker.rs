use crate::interval::CompiledCsgScene;
use crate::scene_script::{ParticleVolume, SceneScript, SolidNode};
use crate::sdf::{CsgOp, SdfShape, bounds_with_modifiers};
use crate::types::{
    AnimMode, FootprintShape, SplatGpu, WorldBuffer, covariance_from_basis, tangent_basis,
};
use glam::Vec3;
use std::collections::HashMap;

/// Minimum entity-level SDF / CSG baking resolution (5 mm for fine character details).
pub const MIN_SDF_BAKE_RES: f32 = 0.005;
/// Conservative lower bound for scene-wide default resolution to avoid accidental scene-wide OOM.
pub const DEFAULT_SCENE_MIN_RES: f32 = 0.035;
/// Maximum SDF / CSG baking resolution.
pub const MAX_SDF_BAKE_RES: f32 = 0.45;

#[cfg(not(target_arch = "wasm32"))]
const TARGET_GRID_AXIS: f32 = 180.0;
#[cfg(target_arch = "wasm32")]
const TARGET_GRID_AXIS: f32 = 128.0;

#[cfg(not(target_arch = "wasm32"))]
const MAX_GRID_AXIS: usize = 220;
#[cfg(target_arch = "wasm32")]
const MAX_GRID_AXIS: usize = 160;

#[cfg(not(target_arch = "wasm32"))]
const MAX_ACTIVE_FINE_BRICKS: usize = 4_096;
#[cfg(target_arch = "wasm32")]
const MAX_ACTIVE_FINE_BRICKS: usize = 1_536;

#[cfg(not(target_arch = "wasm32"))]
const MAX_RAW_SURFACE_SAMPLES: usize = 450_000;
#[cfg(target_arch = "wasm32")]
const MAX_RAW_SURFACE_SAMPLES: usize = 180_000;

/// Telemetry reported by `bake_scene_script_with_stats` for brick-pruning diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub struct BakeBrickStats {
    pub macro_bricks_total: usize,
    pub macro_bricks_culled: usize,
    pub fine_bricks_total: usize,
    pub fine_bricks_culled: usize,
    pub active_fine_bricks: usize,
    pub avg_nodes_per_active_brick: f32,
    /// Effective voxel step actually used after adaptive grid/OOM coarsening.
    pub effective_res: f32,
    /// True when the requested resolution was adaptively coarsened to guard grid/memory budgets.
    pub adaptive_coarsened: bool,
}

#[derive(Clone, Copy)]
struct SurfaceSample {
    pos: Vec3,
    normal: Vec3,
    blend_color: Vec3,
    node_idx: usize,
    init_abs_dist: f32,
    order_idx: u32,
}

/// Normal-aware 3D spatial-hash deduplication for Newton-projected SDF surface samples.
///
/// Eliminates multi-layer coplanar splats produced when both sides of `shell_band` project onto the
/// same zero isosurface, while keeping opposite-facing thin walls (`dot <= normal_dot_thresh`) and
/// sharp creases (e.g. 60° HexPrism ridges / 90° box corners) intact.
fn deduplicate_surface_samples(
    samples: Vec<SurfaceSample>,
    min_dist: f32,
    normal_dot_thresh: f32,
) -> Vec<SurfaceSample> {
    if samples.len() <= 1 || !min_dist.is_finite() || min_dist <= 1e-6 {
        return samples;
    }

    let inv_cell = 1.0 / min_dist;
    let min_dist_sq = min_dist * min_dist;

    // Prioritize samples originally closest to the SDF zero isosurface (deterministic tie-break by order_idx).
    let mut ranked: Vec<usize> = (0..samples.len()).collect();
    ranked.sort_by(|&a, &b| {
        samples[a]
            .init_abs_dist
            .total_cmp(&samples[b].init_abs_dist)
            .then_with(|| samples[a].order_idx.cmp(&samples[b].order_idx))
    });

    let mut cell_heads: HashMap<(i32, i32, i32), u32> = HashMap::with_capacity(samples.len());
    let mut accepted: Vec<usize> = Vec::with_capacity(samples.len());
    let mut next_in_cell: Vec<u32> = Vec::with_capacity(samples.len());

    'outer: for idx in ranked {
        let s = samples[idx];
        let cx = (s.pos.x * inv_cell).floor() as i32;
        let cy = (s.pos.y * inv_cell).floor() as i32;
        let cz = (s.pos.z * inv_cell).floor() as i32;

        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(&head) = cell_heads.get(&(cx + dx, cy + dy, cz + dz)) {
                        let mut cur = head;
                        while cur != u32::MAX {
                            let other = samples[accepted[cur as usize]];
                            if (other.pos - s.pos).length_squared() < min_dist_sq
                                && other.normal.dot(s.normal) > normal_dot_thresh
                            {
                                continue 'outer;
                            }
                            cur = next_in_cell[cur as usize];
                        }
                    }
                }
            }
        }

        let acc_slot = accepted.len() as u32;
        accepted.push(idx);
        let prev_head = cell_heads.insert((cx, cy, cz), acc_slot).unwrap_or(u32::MAX);
        next_in_cell.push(prev_head);
    }

    // Restore deterministic grid traversal order for downstream RNG jitter/seed coherence.
    accepted.sort_unstable_by_key(|&idx| samples[idx].order_idx);
    accepted.into_iter().map(|idx| samples[idx]).collect()
}

/// Deterministic fast hash RNG for organic baking jitter and particle emission.
#[derive(Clone, Copy)]
struct FastRng(u32);

impl FastRng {
    fn new(seed: u32) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9))
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() & 0x00FF_FFFF) as f32 / 16_777_216.0
    }

    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

fn scene_aabb(solids: &[SolidNode], pad: f32) -> (Vec3, Vec3) {
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    for node in solids {
        if matches!(node.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. }) {
            continue;
        }
        let local_ext =
            bounds_with_modifiers(&node.shape, &node.modifiers) * Vec3::from(node.scale).abs();
        // Conservative rotated bounding sphere half-extent
        let r = local_ext.length();
        let c = Vec3::from(node.pos);
        if !c.is_finite() || !r.is_finite() {
            continue;
        }
        bmin = bmin.min(c - Vec3::splat(r));
        bmax = bmax.max(c + Vec3::splat(r));
    }
    if !bmin.is_finite() || !bmax.is_finite() {
        return (Vec3::splat(-2.0), Vec3::splat(2.0));
    }
    (bmin - Vec3::splat(pad), bmax + Vec3::splat(pad))
}

/// Bake a declarative `SceneScript` (SDF CSG solids + particle emitters) into a 64B-per-splat `WorldBuffer`.
pub fn bake_scene_script(script: &SceneScript, res_override: Option<f32>) -> WorldBuffer {
    bake_scene_script_with_stats(script, res_override).0
}

/// Bake a declarative `SceneScript` using two-level (`32^3 -> 8^3`) interval-arithmetic brick culling,
/// per-brick CSG expression tape pruning, and deterministic multi-threaded brick sampling.
pub fn bake_scene_script_with_stats(
    script: &SceneScript,
    res_override: Option<f32>,
) -> (WorldBuffer, BakeBrickStats) {
    let raw_res = res_override.unwrap_or(script.default_res);
    let mut res = if raw_res.is_finite() {
        raw_res.clamp(MIN_SDF_BAKE_RES, MAX_SDF_BAKE_RES)
    } else {
        0.10
    };
    let mut splats = Vec::with_capacity(16_384);
    let mut rng = FastRng::new(0x1337_CAFE);
    let mut stats = BakeBrickStats {
        effective_res: res,
        ..Default::default()
    };

    if !script.solids.is_empty() {
        let compiled = CompiledCsgScene::compile(&script.solids);
        let full_tape: Vec<usize> = (0..compiled.solids.len()).collect();

        let (mut bmin, mut bmax) = scene_aabb(&script.solids, res * 2.0);
        // Adaptively guard grid density so fine-detail character parts (eyes, nose, claws, whiskers)
        // can bake down to 5 mm without overflowing brick grids or truncating large architecture.
        let max_extent = (bmax.x - bmin.x)
            .max(bmax.y - bmin.y)
            .max(bmax.z - bmin.z);
        if max_extent.is_finite() {
            let min_safe_res = (max_extent.max(1e-3) / TARGET_GRID_AXIS).max(MIN_SDF_BAKE_RES);
            if res < min_safe_res {
                res = min_safe_res;
                stats.adaptive_coarsened = true;
                let (nbmin, nbmax) = scene_aabb(&script.solids, res * 2.0);
                bmin = nbmin;
                bmax = nbmax;
            }
        }

        const MACRO_STEP: usize = 32;
        const BRICK_STEP: usize = 8;

        struct ActiveBrick {
            ix0: usize,
            ix1: usize,
            iy0: usize,
            iy1: usize,
            iz0: usize,
            iz1: usize,
            tape: Vec<usize>,
        }

        let mut active_bricks: Vec<ActiveBrick> = Vec::new();
        let mut macro_tape: Vec<usize> = Vec::with_capacity(compiled.solids.len());
        let mut cell_scratch: Vec<usize> = Vec::with_capacity(compiled.solids.len());
        let mut sum_active_nodes = 0usize;
        let mut nx = 1usize;
        let mut ny = 1usize;
        let mut shell_band = res * 0.85;
        let mut grad_eps = (res * 0.25).max(1e-3);

        // Two-stage adaptive brick culling: if a volume-filling SDF (e.g. Repeat / high-freq Noise)
        // activates more than `MAX_ACTIVE_FINE_BRICKS`, coarsen `res` smoothly and re-prune to prevent OOM.
        for attempt in 0..4 {
            nx = (((bmax.x - bmin.x) / res).ceil() as usize).clamp(1, MAX_GRID_AXIS);
            ny = (((bmax.y - bmin.y) / res).ceil() as usize).clamp(1, MAX_GRID_AXIS);
            let nz = (((bmax.z - bmin.z) / res).ceil() as usize).clamp(1, MAX_GRID_AXIS);
            shell_band = res * 0.85;
            grad_eps = (res * 0.25).max(1e-3);
            let newton_pad = Vec3::splat(res * 3.0 + grad_eps);

            active_bricks.clear();
            sum_active_nodes = 0;
            stats.macro_bricks_total = 0;
            stats.macro_bricks_culled = 0;
            stats.fine_bricks_total = 0;
            stats.fine_bricks_culled = 0;

            // Level 0 (32^3 macro bricks) -> Level 1 (8^3 fine bricks) conservative interval pruning
            let mut mz = 0usize;
            while mz <= nz {
                let mz1 = (mz + MACRO_STEP - 1).min(nz);
                let mut my = 0usize;
                while my <= ny {
                    let my1 = (my + MACRO_STEP - 1).min(ny);
                    let mut mx = 0usize;
                    while mx <= nx {
                        let mx1 = (mx + MACRO_STEP - 1).min(nx);
                        stats.macro_bricks_total += 1;

                        let macro_min = bmin + Vec3::new(mx as f32, my as f32, mz as f32) * res;
                        let macro_max =
                            bmin + Vec3::new(mx1 as f32, my1 as f32, mz1 as f32) * res;
                        // Reject macro brick cleanly using un-padded voxel AABB
                        let macro_cell_iv = compiled.prune_tape_for_box(
                            macro_min,
                            macro_max,
                            &full_tape,
                            &mut cell_scratch,
                        );
                        if macro_cell_iv.lo > shell_band || macro_cell_iv.hi < -shell_band {
                            stats.macro_bricks_culled += 1;
                            mx += MACRO_STEP;
                            continue;
                        }

                        // Build Newton-padded macro tape so child bricks can prune safely from it
                        let _ = compiled.prune_tape_for_box(
                            macro_min - newton_pad,
                            macro_max + newton_pad,
                            &full_tape,
                            &mut macro_tape,
                        );

                        // Subdivide surviving macro brick into 8^3 fine sampling bricks
                        let mut bz = mz;
                        while bz <= mz1 {
                            let bz1 = (bz + BRICK_STEP - 1).min(mz1);
                            let mut by = my;
                            while by <= my1 {
                                let by1 = (by + BRICK_STEP - 1).min(my1);
                                let mut bx = mx;
                                while bx <= mx1 {
                                    let bx1 = (bx + BRICK_STEP - 1).min(mx1);
                                    stats.fine_bricks_total += 1;

                                    let fmin =
                                        bmin + Vec3::new(bx as f32, by as f32, bz as f32) * res;
                                    let fmax =
                                        bmin + Vec3::new(bx1 as f32, by1 as f32, bz1 as f32) * res;
                                    let fine_iv = compiled.prune_tape_for_box(
                                        fmin,
                                        fmax,
                                        &macro_tape,
                                        &mut cell_scratch,
                                    );
                                    if fine_iv.lo > shell_band || fine_iv.hi < -shell_band {
                                        stats.fine_bricks_culled += 1;
                                        bx += BRICK_STEP;
                                        continue;
                                    }

                                    let mut brick_tape =
                                        Vec::with_capacity(macro_tape.len().min(8));
                                    let _ = compiled.prune_tape_for_box(
                                        fmin - newton_pad,
                                        fmax + newton_pad,
                                        &macro_tape,
                                        &mut brick_tape,
                                    );
                                    if !brick_tape.is_empty() {
                                        sum_active_nodes += brick_tape.len();
                                        active_bricks.push(ActiveBrick {
                                            ix0: bx,
                                            ix1: bx1,
                                            iy0: by,
                                            iy1: by1,
                                            iz0: bz,
                                            iz1: bz1,
                                            tape: brick_tape,
                                        });
                                    }
                                    bx += BRICK_STEP;
                                }
                                by += BRICK_STEP;
                            }
                            bz += BRICK_STEP;
                        }
                        mx += MACRO_STEP;
                    }
                    my += MACRO_STEP;
                }
                mz += MACRO_STEP;
            }

            if active_bricks.len() <= MAX_ACTIVE_FINE_BRICKS || attempt == 3 {
                break;
            }
            let ratio = active_bricks.len() as f32 / MAX_ACTIVE_FINE_BRICKS as f32;
            res *= ratio.cbrt().max(1.25);
            stats.adaptive_coarsened = true;
            let (nbmin, nbmax) = scene_aabb(&script.solids, res * 2.0);
            bmin = nbmin;
            bmax = nbmax;
        }

        stats.effective_res = res;
        stats.active_fine_bricks = active_bricks.len();
        stats.avg_nodes_per_active_brick = if active_bricks.is_empty() {
            0.0
        } else {
            sum_active_nodes as f32 / active_bricks.len() as f32
        };

        let stride_x = nx + 1;
        let stride_xy = stride_x * (ny + 1);
        let sample_brick = |brick: &ActiveBrick, out: &mut Vec<SurfaceSample>| {
            let tape = &brick.tape;
            for iz in brick.iz0..=brick.iz1 {
                let wz = bmin.z + iz as f32 * res;
                let z_off = iz * stride_xy;
                for iy in brick.iy0..=brick.iy1 {
                    let wy = bmin.y + iy as f32 * res;
                    let yz_off = z_off + iy * stride_x;
                    for ix in brick.ix0..=brick.ix1 {
                        let wx = bmin.x + ix as f32 * res;
                        let p0 = Vec3::new(wx, wy, wz);
                        let hit0 = compiled.eval_tape(tape, p0);
                        if hit0.dist.abs() > shell_band {
                            continue;
                        }

                        // Project voxel sample directly onto the SDF zero isosurface via 3 Newton steps
                        let mut p = p0;
                        let mut hit = hit0;
                        let mut last_grad_len = 1.0f32;
                        for _ in 0..3 {
                            let g = compiled.estimate_gradient_tape(tape, p, grad_eps);
                            let g_len = g.length();
                            if !g_len.is_finite() || g_len < 1e-4 {
                                break;
                            }
                            last_grad_len = g_len.max(0.15);
                            let n = g / g_len;
                            let d_geom = hit.dist / last_grad_len;
                            let step = d_geom.clamp(-res * 0.9, res * 0.9);
                            p -= n * step;
                            hit = compiled.eval_tape(tape, p);
                            if (hit.dist / last_grad_len).abs() < res * 0.05 {
                                break;
                            }
                        }

                        let final_geom_dist = hit.dist / last_grad_len.max(0.15);
                        if !final_geom_dist.is_finite() || final_geom_dist.abs() > res * 0.45 {
                            continue;
                        }

                        let n = compiled.estimate_normal_tape(tape, p, grad_eps);
                        let normal = if n.length_squared() > 1e-4 { n } else { Vec3::Y };
                        let init_abs_dist = (hit0.dist / last_grad_len.max(0.15)).abs();
                        let base_order = (yz_off + ix) as u32;

                        out.push(SurfaceSample {
                            pos: p,
                            normal,
                            blend_color: hit.blend_color,
                            node_idx: hit.node_idx,
                            init_abs_dist,
                            order_idx: base_order.saturating_mul(2),
                        });

                        // Adaptive crease candidate: probe normal divergence along tangent basis
                        // and emit a sharp-edge ridge candidate BEFORE spatial deduplication!
                        let (bt1, bt2) = tangent_basis(normal);
                        let probe = (res * 0.48).max(grad_eps * 1.25);
                        let nt1 = compiled.estimate_normal_tape(tape, p + bt1 * probe, grad_eps);
                        let nt2 = compiled.estimate_normal_tape(tape, p + bt2 * probe, grad_eps);
                        let d1 = if nt1.length_squared() > 1e-4 { normal.dot(nt1).clamp(-1.0, 1.0) } else { 1.0 };
                        let d2 = if nt2.length_squared() > 1e-4 { normal.dot(nt2).clamp(-1.0, 1.0) } else { 1.0 };
                        if 1.0 - d1.min(d2) > 0.35 {
                            let ridge_dir = if d1 < d2 { bt1 } else { bt2 };
                            let mut p_sub = p + ridge_dir * (res * 0.42);
                            let h_sub = compiled.eval_tape(tape, p_sub);
                            let d_sub = h_sub.dist / last_grad_len.max(0.15);
                            if d_sub.is_finite() && d_sub.abs() < res * 0.6 {
                                p_sub -= normal * d_sub;
                                let n_sub = compiled.estimate_normal_tape(tape, p_sub, grad_eps);
                                let n_sub = if n_sub.length_squared() > 1e-4 { n_sub } else { normal };
                                out.push(SurfaceSample {
                                    pos: p_sub,
                                    normal: n_sub,
                                    blend_color: h_sub.blend_color,
                                    node_idx: h_sub.node_idx,
                                    init_abs_dist: init_abs_dist + res * 0.25,
                                    order_idx: base_order.saturating_mul(2).saturating_add(1),
                                });
                            }
                        }
                    }
                }
            }
        };

        // Deterministic parallel brick sampling on native multi-core CPUs (sequential on wasm32 or tiny scenes)
        let mut raw_samples: Vec<SurfaceSample> = Vec::with_capacity(16_384);
        #[cfg(not(target_arch = "wasm32"))]
        let worker_count = if active_bricks.len() >= 16 {
            std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 8))
                .unwrap_or(1)
        } else {
            1
        };
        #[cfg(target_arch = "wasm32")]
        let worker_count = 1usize;

        if worker_count <= 1 {
            for brick in &active_bricks {
                sample_brick(brick, &mut raw_samples);
            }
        } else {
            let chunk_len = active_bricks.len().div_ceil(worker_count);
            let mut per_worker: Vec<Vec<SurfaceSample>> =
                (0..worker_count).map(|_| Vec::new()).collect();
            std::thread::scope(|s| {
                for (w_idx, out_buf) in per_worker.iter_mut().enumerate() {
                    let start = w_idx * chunk_len;
                    if start >= active_bricks.len() {
                        continue;
                    }
                    let end = (start + chunk_len).min(active_bricks.len());
                    let slice = &active_bricks[start..end];
                    s.spawn(move || {
                        for brick in slice {
                            sample_brick(brick, out_buf);
                        }
                    });
                }
            });
            for mut buf in per_worker {
                raw_samples.append(&mut buf);
            }
        }

        // Final defense-in-depth memory guard against pathological volume-filling SDFs:
        // deterministically stride-decimate raw samples before spatial hash deduplication.
        if raw_samples.len() > MAX_RAW_SURFACE_SAMPLES {
            let stride = raw_samples.len().div_ceil(MAX_RAW_SURFACE_SAMPLES).max(2);
            let mut keep = 0usize;
            for idx in (0..raw_samples.len()).step_by(stride) {
                raw_samples[keep] = raw_samples[idx];
                keep += 1;
            }
            raw_samples.truncate(keep);
            stats.adaptive_coarsened = true;
        }

        // Deduplicate coplanar multi-layer projections on the same sheet (`min_dist = 0.55 * res`,
        // `normal_dot > 0.55` preserves 60° HexPrism edges, 90° corners, and thin two-sided walls).
        let deduped = deduplicate_surface_samples(raw_samples, res * 0.55, 0.55);
        splats.reserve(deduped.len());
        let mut jitter_tape: Vec<usize> = Vec::with_capacity(compiled.solids.len().min(8));

        for sample in deduped {
            let mut p = sample.pos;
            let mut normal = sample.normal;
            let node = &script.solids[sample.node_idx];
            let (mut t1, mut t2) = tangent_basis(normal);

            // Tangential organic jitter to eliminate moire grids
            let jpad = Vec3::splat(res * 1.5 + grad_eps);
            let _ = compiled.prune_tape_for_box(p - jpad, p + jpad, &full_tape, &mut jitter_tape);
            let use_tape = if jitter_tape.is_empty() {
                &full_tape[..]
            } else {
                &jitter_tape[..]
            };
            if node.jitter > 0.0 {
                let j1 = rng.range(-0.5, 0.5) * res * node.jitter;
                let j2 = rng.range(-0.5, 0.5) * res * node.jitter;
                p += t1 * j1 + t2 * j2;
                let hd = compiled.eval_tape(use_tape, p).dist;
                p -= normal * hd;
                let n_re = compiled.estimate_normal_tape(use_tape, p, grad_eps);
                if n_re.length_squared() > 1e-4 {
                    normal = n_re;
                    let basis = tangent_basis(normal);
                    t1 = basis.0;
                    t2 = basis.1;
                }
            }

            // Ink Studio Adaptive Curvature / Bevel / Crease SDF Baking:
            // Probe neighbor normals along `(t1, t2)` at `probe = res * 0.48` to measure local curvature.
            let probe = (res * 0.48).max(grad_eps * 1.25);
            let n_t1 = compiled.estimate_normal_tape(use_tape, p + t1 * probe, grad_eps);
            let n_t2 = compiled.estimate_normal_tape(use_tape, p + t2 * probe, grad_eps);
            let dot1 = if n_t1.length_squared() > 1e-4 {
                normal.dot(n_t1).clamp(-1.0, 1.0)
            } else {
                1.0
            };
            let dot2 = if n_t2.length_squared() > 1e-4 {
                normal.dot(n_t2).clamp(-1.0, 1.0)
            } else {
                1.0
            };
            let curvature = (1.0 - dot1.min(dot2)).clamp(0.0, 1.0);
            // Tighten disc footprint on sharp edges/bevels/creases so CSG seams & 3D text stay razor-sharp!
            let curv_tighten = 1.0 / (1.0 + 0.45 * curvature);

            // Optional `FacetedSurface` ridge darkening along inter-facet creases
            let ridge_darken_amt = node
                .modifiers
                .iter()
                .find_map(|m| match *m {
                    crate::sdf::SdfModifier::FacetedSurface { ridge_darken, .. } => {
                        Some(ridge_darken.clamp(0.0, 0.85))
                    }
                    _ => None,
                })
                .unwrap_or(0.0);
            let ridge_mul = if ridge_darken_amt > 1e-4 && curvature > 0.12 {
                (1.0 - ridge_darken_amt * ((curvature - 0.12) * 2.2).clamp(0.0, 1.0)).clamp(0.2, 1.0)
            } else {
                1.0
            };

            // Slight organic brightness modulation for rich pixel-art texture
            let noise = if node.color_noise > 0.0 {
                1.0 + rng.range(-node.color_noise, node.color_noise)
            } else {
                1.0
            };
            let col = (sample.blend_color * noise * ridge_mul).clamp(Vec3::ZERO, Vec3::ONE);
            let rgb = [
                (col.x * 255.0).round() as u8,
                (col.y * 255.0).round() as u8,
                (col.z * 255.0).round() as u8,
            ];

            // Tangent-aligned flattened surfel covariance (anisotropically tightened along sharp curvature axis!)
            let base_sigma = res * node.splat_scale * rng.range(0.92, 1.08);
            let sigma_t1 = (base_sigma / (1.0 + 0.55 * (1.0 - dot1).clamp(0.0, 1.0))).max(res * 0.25);
            let sigma_t2 = (base_sigma / (1.0 + 0.55 * (1.0 - dot2).clamp(0.0, 1.0))).max(res * 0.25);
            let sigma_n = (base_sigma * curv_tighten * node.anisotropy.clamp(0.12, 1.0)).max(res * 0.10);
            let cov = covariance_from_basis(t1, t2, normal, sigma_t1, sigma_t2, sigma_n);

            let phase = rng.range(0.0, std::f32::consts::TAU)
                + (p.x * 0.7 + p.z * 0.5 + p.y * 0.3);
            let seed = (rng.next_u32() & 0xFF) as u8;

            let mut sp = SplatGpu::new(
                p,
                node.density.clamp(0.05, 1.0),
                cov,
                rgb,
                node.ramp_id,
                node.kind_id,
                node.footprint,
                seed,
                normal,
                node.anim_mode,
                phase,
                node.anim_speed,
                node.anim_range,
            );
            sp.cov1_kind[3] = crate::types::pack_kind_footprint_mat(
                node.kind_id,
                node.footprint,
                seed,
                sample.node_idx as u16,
            );
            splats.push(sp);
        }
    }

    // Emit procedural particle volumes (waterfalls, embers, clouds, runes)
    for em in &script.emitters {
        emit_particles(em, &mut splats);
    }

    let mut world = WorldBuffer::from_splats(script.name.clone(), splats);
    world.background = script.background;
    world.default_palette = script.default_palette.clone();
    (world, stats)
}

fn emit_particles(em: &ParticleVolume, out: &mut Vec<SplatGpu>) {
    let mut rng = FastRng::new(em.seed ^ 0x5A17_9321);
    let center = Vec3::from(em.center);
    let half = Vec3::from(em.half_extents);
    let c0 = Vec3::new(
        em.color[0] as f32 / 255.0,
        em.color[1] as f32 / 255.0,
        em.color[2] as f32 / 255.0,
    );
    let c1 = em
        .color_alt
        .map(|c| Vec3::new(c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0))
        .unwrap_or(c0);

    for _ in 0..em.count {
        let p = center
            + Vec3::new(
                rng.range(-half.x, half.x),
                rng.range(-half.y, half.y),
                rng.range(-half.z, half.z),
            );
        let t = rng.next_f32();
        let col = c0.lerp(c1, t);
        let rgb = [
            (col.x * 255.0).round() as u8,
            (col.y * 255.0).round() as u8,
            (col.z * 255.0).round() as u8,
        ];
        let r = em.radius * rng.range(0.7, 1.3);
        let cov = covariance_from_basis(Vec3::X, Vec3::Z, Vec3::Y, r, r, r);
        let normal = Vec3::new(rng.range(-0.5, 0.5), 1.0, rng.range(-0.5, 0.5)).normalize();
        let phase = rng.range(0.0, std::f32::consts::TAU);
        let seed = (rng.next_u32() & 0xFF) as u8;

        out.push(SplatGpu::new(
            p,
            em.density.clamp(0.05, 1.0),
            cov,
            rgb,
            em.ramp_id,
            em.kind_id,
            em.footprint,
            seed,
            normal,
            em.anim_mode,
            phase,
            em.anim_speed,
            em.anim_range,
        ));
    }
}

/// Direct parametric ring-sweep surfel baker (`4A` Path 2):
/// Sweeps a 2D cross-section profile along the arc-length LUT of `spline` in `O(L / ring_step * radial_segments)`,
/// bypassing `220^3` dense voxel grids for crisp high-resolution ropes, vines, pipes, bridges, and rivers.
pub fn bake_spline_sweep_direct(
    spline: &engine_curve::Spline3D,
    sweep: &engine_curve::SplineSweepComp,
    mat: &crate::components::PixelMaterialComp,
    kind_id: u16,
) -> Vec<SplatGpu> {
    if !sweep.enabled {
        return Vec::new();
    }
    let lut = spline.build_lut();
    if lut.samples.len() < 2 || lut.total_length <= 1e-4 {
        return Vec::new();
    }
    let step = sweep.ring_step.clamp(0.03, 4.0);
    let rings = lut.resample_uniform(step);
    let radial_segs = (sweep.radial_segments as usize).clamp(4, 48);
    let mut out = Vec::with_capacity((rings.len() * radial_segs).min(120_000));
    let mut rng = FastRng::new((kind_id as u32).wrapping_mul(0x9E37_79B9) ^ 0x51A7);
    let rgb = mat.color;
    let ramp_id = mat.ramp_id;
    let footprint = mat.footprint;
    let density = mat.opacity.clamp(0.05, 1.0);

    for (ri, sp) in rings.iter().enumerate() {
        let center = sp.pos_vec();
        let tangent = sp.tangent_vec();
        let normal = sp.normal_vec();
        let binormal = sp.binormal_vec();
        let t_norm = if rings.len() > 1 {
            ri as f32 / (rings.len() - 1) as f32
        } else {
            0.0
        };
        let ring2d = sweep.sample_ring_2d_at_t(t_norm, sp.radius, sp.width);
        let ring_n = ring2d.len().max(1);
        let approx_perim = match &sweep.profile {
            engine_curve::SweepProfile::Circle => std::f32::consts::TAU * sp.radius.max(0.02),
            engine_curve::SweepProfile::Ribbon { .. } => 2.0 * sp.width.max(0.1),
            _ => 4.0 * (sp.radius + sp.width * 0.25).max(0.05),
        };
        let s_ring = ((approx_perim / ring_n as f32) * 0.72).clamp(0.015, 1.2);
        let s_tan = (step * 0.70).clamp(0.015, 1.5);
        let s_thick = (s_ring.min(s_tan) * 0.28).clamp(0.008, 0.25);

        for (pi, &(xy, n2)) in ring2d.iter().enumerate() {
            let p = center + binormal * xy[0] + normal * xy[1];
            let n3 = (binormal * n2[0] + normal * n2[1]).normalize_or_zero();
            let n3 = if n3.length_squared() > 1e-5 { n3 } else { normal };
            let t_ring = tangent.cross(n3).normalize_or_zero();
            let t_ring = if t_ring.length_squared() > 1e-5 {
                t_ring
            } else {
                binormal
            };
            let cov = covariance_from_basis(tangent, t_ring, n3, s_tan, s_ring, s_thick);
            let seed = ((rng.next_u32() ^ (ri as u32 * 31) ^ (pi as u32 * 17)) & 0xFF) as u8;
            out.push(SplatGpu::new(
                p,
                density,
                cov,
                rgb,
                ramp_id,
                kind_id,
                footprint,
                seed,
                n3,
                AnimMode::Static,
                (ri as f32 * 0.15) % std::f32::consts::TAU,
                0.0,
                0.0,
            ));
        }
    }

    // Optional flat end-caps for open splines
    if sweep.cap_ends && !lut.closed && rings.len() >= 2 {
        for (sp, sign) in [(rings.first().unwrap(), -1.0f32), (rings.last().unwrap(), 1.0f32)] {
            let c = sp.pos_vec();
            let n_cap = sp.tangent_vec() * sign;
            let (t1, t2) = tangent_basis(n_cap);
            let cap_r = sp.radius.max(0.03) * 0.85;
            let cov = covariance_from_basis(t1, t2, n_cap, cap_r, cap_r, (cap_r * 0.25).max(0.01));
            out.push(SplatGpu::new(
                c,
                density,
                cov,
                rgb,
                ramp_id,
                kind_id,
                footprint,
                (rng.next_u32() & 0xFF) as u8,
                n_cap,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            ));
        }
    }
    out
}

/// Generate a high-count procedural Galaxy / Vortex stress field (e.g. 250k - 500k splats)
/// for benchmarking GPU culling, GPU Radix Sort, and draw_indirect throughput.
pub fn generate_stress_field(count: usize) -> WorldBuffer {
    let mut splats = Vec::with_capacity(count);
    let mut rng = FastRng::new(0xBEEF_4242);
    let arms = 4.0f32;

    for i in 0..count {
        let frac = (i as f32 + 0.5) / count.max(1) as f32;
        let arm = (i % 4) as f32;
        let r = 0.25 + frac.powf(0.65) * 4.2;
        let angle = arm * (std::f32::consts::TAU / arms) + r * 1.45 + rng.range(-0.42, 0.42);
        let y = rng.range(-0.35, 0.35) * (1.2 - frac * 0.8);
        let pos = Vec3::new(angle.cos() * r, y, angle.sin() * r);

        // Warm core -> cyan/magenta outer spiral
        let col = if r < 1.2 {
            Vec3::new(1.0, 0.88, 0.52).lerp(Vec3::new(1.0, 0.45, 0.35), r / 1.2)
        } else {
            let t = ((r - 1.2) / 3.2).clamp(0.0, 1.0);
            Vec3::new(0.95, 0.38, 0.62).lerp(Vec3::new(0.24, 0.78, 0.98), t)
        };
        let rgb = [
            (col.x * 255.0) as u8,
            (col.y * 255.0) as u8,
            (col.z * 255.0) as u8,
        ];

        let size = rng.range(0.025, 0.065) * (1.0 + (1.0 - frac) * 0.6);
        let cov = covariance_from_basis(Vec3::X, Vec3::Z, Vec3::Y, size, size, size * 0.7);
        let footprint = match i % 5 {
            0 => FootprintShape::Star,
            1 => FootprintShape::Diamond,
            2 => FootprintShape::HardDisc,
            3 => FootprintShape::Square,
            _ => FootprintShape::SoftGaussian,
        };
        let kind_id = 1 + (i % 4) as u16;
        let normal = Vec3::new(angle.cos(), 0.7, angle.sin()).normalize();
        let seed = (rng.next_u32() & 0xFF) as u8;

        splats.push(SplatGpu::new(
            pos,
            0.9,
            cov,
            rgb,
            0,
            kind_id,
            footprint,
            seed,
            normal,
            AnimMode::OrbitSwirl,
            angle,
            0.35 / (0.6 + r * 0.5),
            r,
        ));
    }

    let mut wb = WorldBuffer::from_splats(format!("Galaxy Stress Field ({count})"), splats);
    wb.background = [0.04, 0.05, 0.10];
    wb
}

/// Built-in Preset 1: Floating Pixel Island diorama (grass, rocky spire, swaying pine canopy,
/// waterfall emitter, floating glowing crystal).
pub fn preset_floating_island() -> SceneScript {
    SceneScript {
        name: "Floating Pixel Island".to_string(),
        default_res: 0.105,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.11, 0.15, 0.26],
        solids: vec![
            // Rocky island underside cone
            SolidNode {
                name: "RockUnderside".into(),
                shape: SdfShape::Cone {
                    radius: 2.1,
                    height: 2.3,
                },
                op: CsgOp::Union,
                pos: [0.0, -1.15, 0.0],
                rot_deg: [180.0, 0.0, 0.0],
                scale: [1.0, 1.0, 0.92],
                color: [112, 102, 118],
                ramp_id: 2,
                kind_id: 1,
                footprint: FootprintShape::Chip,
                density: 0.98,
                anisotropy: 0.26,
                splat_scale: 0.88,
                jitter: 0.35,
                color_noise: 0.14,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
                modifiers: Vec::new(),
            },
            // Secondary boulder shelf
            SolidNode {
                name: "SideBoulder".into(),
                shape: SdfShape::Ellipsoid {
                    radii: [0.85, 0.55, 0.75],
                },
                op: CsgOp::SmoothUnion { k: 0.25 },
                pos: [-1.1, -0.55, 0.7],
                rot_deg: [0.0, 25.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                color: [126, 115, 130],
                ramp_id: 2,
                kind_id: 1,
                footprint: FootprintShape::Chip,
                density: 0.98,
                anisotropy: 0.26,
                splat_scale: 0.88,
                jitter: 0.35,
                color_noise: 0.14,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
                modifiers: Vec::new(),
            },
            // Lush grassy top cap
            SolidNode {
                name: "GrassCap".into(),
                shape: SdfShape::Cylinder {
                    radius: 2.15,
                    half_height: 0.26,
                },
                op: CsgOp::SmoothUnion { k: 0.14 },
                pos: [0.0, 0.06, 0.0],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 0.92],
                color: [99, 199, 77],
                ramp_id: 1,
                kind_id: 2,
                footprint: FootprintShape::HardDisc,
                density: 0.98,
                anisotropy: 0.22,
                splat_scale: 0.88,
                jitter: 0.35,
                color_noise: 0.12,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
                modifiers: Vec::new(),
            },
            // Carved pond basin on top right
            SolidNode {
                name: "PondCut".into(),
                shape: SdfShape::Ellipsoid {
                    radii: [0.85, 0.32, 0.80],
                },
                op: CsgOp::SmoothSubtract { k: 0.08 },
                pos: [0.95, 0.32, 0.65],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                color: [58, 128, 196],
                ramp_id: 3,
                kind_id: 3,
                footprint: FootprintShape::Square,
                density: 0.95,
                anisotropy: 0.25,
                splat_scale: 0.85,
                jitter: 0.2,
                color_noise: 0.05,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
                modifiers: Vec::new(),
            },
            // Pond water surface
            SolidNode {
                name: "PondWater".into(),
                shape: SdfShape::Cylinder {
                    radius: 0.78,
                    half_height: 0.08,
                },
                op: CsgOp::Union,
                pos: [0.95, 0.12, 0.65],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 0.92],
                color: [44, 200, 238],
                ramp_id: 3,
                kind_id: 3,
                footprint: FootprintShape::Square,
                density: 0.92,
                anisotropy: 0.2,
                splat_scale: 0.90,
                jitter: 0.25,
                color_noise: 0.08,
                anim_mode: AnimMode::BobFloat,
                anim_speed: 2.2,
                anim_range: 0.03,
                modifiers: Vec::new(),
            },
            // Tree trunk
            SolidNode {
                name: "TreeTrunk".into(),
                shape: SdfShape::Capsule {
                    radius: 0.22,
                    half_height: 0.72,
                },
                op: CsgOp::Union,
                pos: [-0.65, 0.95, -0.35],
                rot_deg: [4.0, 0.0, -5.0],
                scale: [1.0, 1.0, 1.0],
                color: [145, 86, 58],
                ramp_id: 4,
                kind_id: 4,
                footprint: FootprintShape::Square,
                density: 0.98,
                anisotropy: 0.26,
                splat_scale: 0.86,
                jitter: 0.3,
                color_noise: 0.12,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
                modifiers: Vec::new(),
            },
            // Stylized tree foliage clusters (wind-swaying!)
            SolidNode {
                name: "CanopyMain".into(),
                shape: SdfShape::Sphere { radius: 0.82 },
                op: CsgOp::Union,
                pos: [-0.68, 1.92, -0.35],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.15, 0.88, 1.1],
                color: [62, 168, 86],
                ramp_id: 1,
                kind_id: 5,
                footprint: FootprintShape::Chip,
                density: 0.98,
                anisotropy: 0.32,
                splat_scale: 0.96,
                jitter: 0.45,
                color_noise: 0.16,
                anim_mode: AnimMode::WindSway,
                anim_speed: 1.8,
                anim_range: 0.06,
                modifiers: Vec::new(),
            },
            SolidNode {
                name: "CanopyTop".into(),
                shape: SdfShape::Sphere { radius: 0.56 },
                op: CsgOp::SmoothUnion { k: 0.22 },
                pos: [-0.45, 2.48, -0.22],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 0.9, 1.0],
                color: [128, 224, 92],
                ramp_id: 1,
                kind_id: 5,
                footprint: FootprintShape::Chip,
                density: 0.98,
                anisotropy: 0.32,
                splat_scale: 0.95,
                jitter: 0.45,
                color_noise: 0.14,
                anim_mode: AnimMode::WindSway,
                anim_speed: 2.1,
                anim_range: 0.08,
                modifiers: Vec::new(),
            },
            // Floating glowing magenta crystal (bobbing!)
            SolidNode {
                name: "FloatingCrystal".into(),
                shape: SdfShape::Cone {
                    radius: 0.36,
                    height: 0.85,
                },
                op: CsgOp::Union,
                pos: [0.78, 1.65, -0.52],
                rot_deg: [8.0, 20.0, 6.0],
                scale: [1.0, 1.0, 1.0],
                color: [248, 108, 178],
                ramp_id: 5,
                kind_id: 6,
                footprint: FootprintShape::Diamond,
                density: 0.98,
                anisotropy: 0.22,
                splat_scale: 0.84,
                jitter: 0.2,
                color_noise: 0.08,
                anim_mode: AnimMode::BobFloat,
                anim_speed: 2.0,
                anim_range: 0.16,
                modifiers: Vec::new(),
            },
            SolidNode {
                name: "CrystalBottom".into(),
                shape: SdfShape::Cone {
                    radius: 0.36,
                    height: 0.55,
                },
                op: CsgOp::Union,
                pos: [0.78, 0.98, -0.52],
                rot_deg: [188.0, 20.0, -6.0],
                scale: [1.0, 1.0, 1.0],
                color: [210, 68, 152],
                ramp_id: 5,
                kind_id: 6,
                footprint: FootprintShape::Diamond,
                density: 0.98,
                anisotropy: 0.22,
                splat_scale: 0.84,
                jitter: 0.2,
                color_noise: 0.08,
                anim_mode: AnimMode::BobFloat,
                anim_speed: 2.0,
                anim_range: 0.16,
                modifiers: Vec::new(),
            },
            // Stone lantern pedestal
            SolidNode {
                name: "StonePillar".into(),
                shape: SdfShape::RoundBox {
                    half_extents: [0.22, 0.38, 0.22],
                    radius: 0.05,
                },
                op: CsgOp::Union,
                pos: [0.18, 0.62, 0.95],
                rot_deg: [0.0, 18.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                color: [188, 182, 196],
                ramp_id: 2,
                kind_id: 7,
                footprint: FootprintShape::Square,
                density: 0.98,
                anisotropy: 0.22,
                splat_scale: 0.84,
                jitter: 0.2,
                color_noise: 0.08,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
                modifiers: Vec::new(),
            },
            // Glowing lantern orb
            SolidNode {
                name: "LanternGlow".into(),
                shape: SdfShape::Sphere { radius: 0.17 },
                op: CsgOp::Union,
                pos: [0.18, 1.14, 0.95],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                color: [255, 224, 102],
                ramp_id: 6,
                kind_id: 8,
                footprint: FootprintShape::Star,
                density: 0.98,
                anisotropy: 0.5,
                splat_scale: 0.9,
                jitter: 0.15,
                color_noise: 0.05,
                anim_mode: AnimMode::PulseBreath,
                anim_speed: 3.0,
                anim_range: 0.04,
                modifiers: Vec::new(),
            },
        ],
        emitters: vec![
            // Cascading waterfall particles pouring off the pond edge
            ParticleVolume {
                name: "Waterfall".into(),
                center: [1.62, -0.85, 1.12],
                half_extents: [0.22, 1.05, 0.18],
                count: 420,
                radius: 0.095,
                color: [56, 206, 245],
                color_alt: Some([225, 248, 255]),
                ramp_id: 3,
                kind_id: 9,
                footprint: FootprintShape::Square,
                density: 0.92,
                anim_mode: AnimMode::WaterFall,
                anim_speed: 1.5,
                anim_range: 2.1,
                seed: 101,
            },
            // Floating magic fireflies around crystal
            ParticleVolume {
                name: "Sparkles".into(),
                center: [0.75, 1.6, -0.45],
                half_extents: [0.85, 0.75, 0.85],
                count: 90,
                radius: 0.055,
                color: [255, 232, 128],
                color_alt: Some([255, 126, 208]),
                ramp_id: 6,
                kind_id: 10,
                footprint: FootprintShape::Star,
                density: 0.95,
                anim_mode: AnimMode::BobFloat,
                anim_speed: 2.8,
                anim_range: 0.25,
                seed: 202,
            },
        ],
    }
}

/// Built-in Preset 2: Retro Monolith Shrine (Archway + Glowing Torus Portal + Pedestal).
pub fn preset_retro_monolith() -> SceneScript {
    SceneScript {
        name: "Retro Monolith Shrine".to_string(),
        default_res: 0.095,
        default_palette: Some("PICO-8".to_string()),
        background: [0.09, 0.07, 0.14],
        solids: vec![
            SolidNode {
                name: "BaseStep1".into(),
                shape: SdfShape::RoundBox {
                    half_extents: [2.1, 0.22, 2.1],
                    radius: 0.06,
                },
                op: CsgOp::Union,
                pos: [0.0, -0.22, 0.0],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                color: [95, 87, 115],
                ramp_id: 2,
                kind_id: 1,
                footprint: FootprintShape::Square,
                density: 0.98,
                anisotropy: 0.22,
                splat_scale: 0.86,
                jitter: 0.25,
                color_noise: 0.10,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
                modifiers: Vec::new(),
            },
            SolidNode {
                name: "BaseStep2".into(),
                shape: SdfShape::RoundBox {
                    half_extents: [1.45, 0.20, 1.45],
                    radius: 0.05,
                },
                op: CsgOp::Union,
                pos: [0.0, 0.18, 0.0],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                color: [130, 124, 148],
                ramp_id: 2,
                kind_id: 2,
                footprint: FootprintShape::Square,
                density: 0.98,
                anisotropy: 0.22,
                splat_scale: 0.86,
                jitter: 0.25,
                color_noise: 0.08,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
                modifiers: Vec::new(),
            },
            SolidNode {
                name: "PortalRing".into(),
                shape: SdfShape::Torus {
                    major_radius: 1.15,
                    minor_radius: 0.26,
                },
                op: CsgOp::Union,
                pos: [0.0, 1.45, 0.0],
                rot_deg: [90.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                color: [194, 195, 199],
                ramp_id: 2,
                kind_id: 3,
                footprint: FootprintShape::Chip,
                density: 0.98,
                anisotropy: 0.24,
                splat_scale: 0.88,
                jitter: 0.3,
                color_noise: 0.12,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
                modifiers: Vec::new(),
            },
            SolidNode {
                name: "CoreOrb".into(),
                shape: SdfShape::Sphere { radius: 0.48 },
                op: CsgOp::Union,
                pos: [0.0, 1.45, 0.0],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                color: [255, 119, 168],
                ramp_id: 5,
                kind_id: 4,
                footprint: FootprintShape::Diamond,
                density: 0.98,
                anisotropy: 0.3,
                splat_scale: 0.9,
                jitter: 0.2,
                color_noise: 0.08,
                anim_mode: AnimMode::BobFloat,
                anim_speed: 2.2,
                anim_range: 0.14,
                modifiers: Vec::new(),
            },
            SolidNode {
                name: "MossClusterL".into(),
                shape: SdfShape::Ellipsoid {
                    radii: [0.55, 0.26, 0.45],
                },
                op: CsgOp::SmoothUnion { k: 0.15 },
                pos: [-1.1, 0.42, 0.85],
                rot_deg: [0.0, 15.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                color: [0, 228, 54],
                ramp_id: 1,
                kind_id: 5,
                footprint: FootprintShape::HardDisc,
                density: 0.98,
                anisotropy: 0.3,
                splat_scale: 0.92,
                jitter: 0.4,
                color_noise: 0.12,
                anim_mode: AnimMode::WindSway,
                anim_speed: 1.6,
                anim_range: 0.03,
                modifiers: Vec::new(),
            },
        ],
        emitters: vec![ParticleVolume {
            name: "PortalSparks".into(),
            center: [0.0, 1.45, 0.0],
            half_extents: [0.85, 0.85, 0.35],
            count: 260,
            radius: 0.065,
            color: [41, 173, 255],
            color_alt: Some([255, 236, 39]),
            ramp_id: 3,
            kind_id: 6,
            footprint: FootprintShape::Star,
            density: 0.95,
            anim_mode: AnimMode::OrbitSwirl,
            anim_speed: 1.2,
            anim_range: 0.9,
            seed: 777,
        }],
    }
}

/// Built-in Preset 3: Footprint & CSG Showcase (all 8 Ink Studio-inspired splat footprints side by side).
pub fn preset_footprint_showcase() -> SceneScript {
    let shapes = [
        (FootprintShape::SoftGaussian, [255, 110, 110], -2.6, 0.9),
        (FootprintShape::HardDisc, [255, 185, 80], -0.85, 0.9),
        (FootprintShape::Square, [105, 215, 110], 0.85, 0.9),
        (FootprintShape::Diamond, [70, 200, 245], 2.6, 0.9),
        (FootprintShape::Chip, [180, 130, 255], -2.6, -0.9),
        (FootprintShape::Cross, [255, 115, 195], -0.85, -0.9),
        (FootprintShape::Star, [255, 235, 95], 0.85, -0.9),
        (FootprintShape::Wedge, [130, 240, 200], 2.6, -0.9),
    ];

    let mut solids = Vec::new();
    for (idx, (fp, color, x, z)) in shapes.iter().enumerate() {
        solids.push(SolidNode {
            name: format!("Footprint_{}", fp.label()),
            shape: SdfShape::Sphere { radius: 0.62 },
            op: CsgOp::Union,
            pos: [*x, 0.62, *z],
            rot_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            color: *color,
            ramp_id: 0,
            kind_id: (idx + 1) as u16,
            footprint: *fp,
            density: 0.98,
            anisotropy: 0.25,
            splat_scale: 1.05,
            jitter: 0.25,
            color_noise: 0.06,
            anim_mode: AnimMode::BobFloat,
            anim_speed: 1.4,
            anim_range: 0.08,
            modifiers: Vec::new(),
        });
    }

    SceneScript {
        name: "Footprint Atlas Showcase".to_string(),
        default_res: 0.115,
        default_palette: Some("Sweetie-16".to_string()),
        background: [0.10, 0.11, 0.18],
        solids,
        emitters: vec![],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_floating_island_produces_valid_splats() {
        let script = preset_floating_island();
        let world = bake_scene_script(&script, Some(0.18));
        assert!(world.splats.len() > 500, "got {} splats", world.splats.len());
        for s in &world.splats {
            assert!(s.pos_density[0].is_finite());
            assert!(s.pos_density[3] > 0.0);
        }
    }

    #[test]
    fn scene_script_ron_and_json_roundtrip() {
        let script = preset_retro_monolith();
        let json = serde_json::to_string(&script).unwrap();
        let back_json: SceneScript = serde_json::from_str(&json).unwrap();
        assert_eq!(back_json.name, script.name);
        assert_eq!(back_json.solids.len(), script.solids.len());

        let ron_text = ron::ser::to_string(&script).unwrap();
        let back_ron: SceneScript = ron::from_str(&ron_text).unwrap();
        assert_eq!(back_ron.name, script.name);
        assert_eq!(back_ron.solids.len(), script.solids.len());
    }

    #[test]
    fn bake_sdf_deduplicates_coplanar_layers_while_preserving_opposing_walls() {
        let res = 0.1;
        let script = SceneScript {
            name: "DedupBox".to_string(),
            default_res: res,
            default_palette: None,
            background: [0.0; 3],
            solids: vec![SolidNode {
                name: "Box".into(),
                shape: SdfShape::RoundBox {
                    half_extents: [0.5, 0.5, 0.04], // Thin slab so +Z and -Z walls sit close together!
                    radius: 0.01,
                },
                op: CsgOp::Union,
                pos: [0.0, 0.0, 0.0],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
                color: [180, 180, 200],
                ramp_id: 0,
                kind_id: 1,
                footprint: FootprintShape::Square,
                density: 0.99,
                anisotropy: 0.22,
                splat_scale: 0.95,
                jitter: 0.0,
                color_noise: 0.0,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
                modifiers: Vec::new(),
            }],
            emitters: Vec::new(),
        };
        let world = bake_scene_script(&script, Some(res));
        assert!(!world.splats.is_empty());

        let min_dist = res * 0.55;
        let min_dist_sq = min_dist * min_dist;
        let mut front_count = 0usize;
        let mut back_count = 0usize;
        for (i, a) in world.splats.iter().enumerate() {
            let pa = a.position();
            let (na, _) = crate::types::unpack_normal_anim(a.anim_extra[3]);
            if na.z > 0.8 {
                front_count += 1;
            } else if na.z < -0.8 {
                back_count += 1;
            }
            for b in &world.splats[i + 1..] {
                let pb = b.position();
                let (nb, _) = crate::types::unpack_normal_anim(b.anim_extra[3]);
                // Packed snorm8 normals have small quantization error, so check > 0.65
                if na.dot(nb) > 0.65 {
                    let d2 = (pa - pb).length_squared();
                    assert!(
                        d2 >= min_dist_sq - 1e-5,
                        "Found coplanar duplicate splats at dist={} < min_dist={} (na={na:?}, nb={nb:?})",
                        d2.sqrt(),
                        min_dist
                    );
                }
            }
        }
        assert!(front_count >= 50, "front wall should stay populated (got {front_count})");
        assert!(back_count >= 50, "opposing back wall must not be culled (got {back_count})");
    }

    #[test]
    fn bake_floating_island_brick_pruning_stats_and_determinism() {
        let script = preset_floating_island();
        let solid_count = script.solids.len();
        let (w1, stats) = bake_scene_script_with_stats(&script, Some(0.10));
        let (w2, _) = bake_scene_script_with_stats(&script, Some(0.10));
        assert_eq!(
            bytemuck::cast_slice::<SplatGpu, u8>(&w1.splats),
            bytemuck::cast_slice::<SplatGpu, u8>(&w2.splats),
            "Multi-threaded brick baking must be 100% deterministic"
        );
        let fine_cull_pct = if stats.fine_bricks_total > 0 {
            100.0 * stats.fine_bricks_culled as f32 / stats.fine_bricks_total as f32
        } else {
            0.0
        };
        eprintln!(
            "Floating Island ({solid_count} solids, res=0.10): splats={}, macro={}/{} culled, fine={}/{} culled ({fine_cull_pct:.1}%), active_bricks={}, avg_nodes/brick={:.2}",
            w1.splats.len(),
            stats.macro_bricks_culled,
            stats.macro_bricks_total,
            stats.fine_bricks_culled,
            stats.fine_bricks_total,
            stats.active_fine_bricks,
            stats.avg_nodes_per_active_brick
        );
        assert!(
            stats.macro_bricks_culled + stats.fine_bricks_culled > 0
                && stats.fine_bricks_culled * 100 >= stats.fine_bricks_total * 70,
            "Interval brick pruning must cull >=70% of fine bricks: {stats:?}"
        );
        assert!(
            stats.avg_nodes_per_active_brick < solid_count as f32,
            "Per-brick CSG tape pruning must shrink active node count: avg={:.2} vs total={solid_count}",
            stats.avg_nodes_per_active_brick
        );
    }

    #[test]
    fn phase2_text_extrude_voxel_surface_faceted_and_multi_profile_loft() {
        use crate::components::PixelMaterialComp;
        use crate::sdf::{SdfModifier, VoxelSurfaceStyle};
        use crate::text_sdf::TextAlign;
        use engine_curve::{ControlPoint, ProfileStation, Spline3D, SplineSweepComp, SweepProfile};

        let make_solid = |name: &str, shape: SdfShape, color: [u8; 3], modifiers: Vec<SdfModifier>| SolidNode {
            name: name.into(),
            shape,
            op: CsgOp::Union,
            pos: [0.0, 0.0, 0.0],
            rot_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
            color,
            ramp_id: 0,
            kind_id: 1,
            footprint: FootprintShape::Square,
            density: 0.99,
            anisotropy: 0.25,
            splat_scale: 0.95,
            jitter: 0.0,
            color_noise: 0.0,
            anim_mode: AnimMode::Static,
            anim_speed: 0.0,
            anim_range: 0.0,
            modifiers,
        };

        // 1. Builtin vector TextExtrude SDF baking
        let text_script = SceneScript {
            name: "phase2_text".into(),
            default_res: 0.055,
            default_palette: None,
            background: [0.08, 0.09, 0.13],
            solids: vec![make_solid(
                "text",
                SdfShape::TextExtrude {
                    text: "SPLAX".into(),
                    font_path: None,
                    size: 1.0,
                    depth: 0.25,
                    bevel: 0.03,
                    letter_spacing: 0.08,
                    align: TextAlign::Center,
                },
                [235, 185, 72],
                Vec::new(),
            )],
            emitters: Vec::new(),
        };
        let text_world = bake_scene_script(&text_script, Some(0.055));
        assert!(
            text_world.splats.len() >= 120,
            "TextExtrude must bake rich 3D lettering splats, got {}",
            text_world.splats.len()
        );
        for s in &text_world.splats {
            let p = s.position();
            assert!(p.x.is_finite() && p.y.is_finite() && p.z.is_finite());
        }

        // 2. VoxelSurface modifier (Cubes)
        let vox_script = SceneScript {
            name: "phase2_vox".into(),
            default_res: 0.055,
            default_palette: None,
            background: [0.08, 0.09, 0.13],
            solids: vec![make_solid(
                "vox",
                SdfShape::Sphere { radius: 0.85 },
                [90, 190, 140],
                vec![SdfModifier::VoxelSurface {
                    cell_size: 0.18,
                    bevel: 0.02,
                    style: VoxelSurfaceStyle::Cubes,
                }],
            )],
            emitters: Vec::new(),
        };
        let vox_world = bake_scene_script(&vox_script, Some(0.055));
        assert!(
            vox_world.splats.len() >= 150,
            "VoxelSurface modifier must bake quantized voxel blocks, got {}",
            vox_world.splats.len()
        );

        // 3. FacetedSurface modifier (K.facets.fromSdf)
        let facet_script = SceneScript {
            name: "phase2_facet".into(),
            default_res: 0.055,
            default_palette: None,
            background: [0.08, 0.09, 0.13],
            solids: vec![make_solid(
                "facet",
                SdfShape::Sphere { radius: 0.8 },
                [140, 165, 220],
                vec![SdfModifier::FacetedSurface {
                    facet_size: 0.35,
                    angular_quant_deg: 24.0,
                    ridge_darken: 0.2,
                }],
            )],
            emitters: Vec::new(),
        };
        let facet_world = bake_scene_script(&facet_script, Some(0.055));
        assert!(
            facet_world.splats.len() >= 120,
            "FacetedSurface modifier must bake planar faceted splats, got {}",
            facet_world.splats.len()
        );

        // 4. Multi-profile SplineSweepComp lofting
        let spline = Spline3D {
            points: vec![
                ControlPoint::at([0.0, 0.0, 0.0]),
                ControlPoint::at([0.0, 0.8, 0.3]),
                ControlPoint::at([0.0, 1.6, 0.0]),
            ],
            closed: false,
            ..Default::default()
        };
        let sweep = SplineSweepComp {
            profile: SweepProfile::Circle,
            stations: vec![
                ProfileStation {
                    t: 0.0,
                    profile: SweepProfile::RoundedRect {
                        aspect: 1.0,
                        corner_radius: 0.15,
                    },
                    scale: [1.0, 1.0],
                    twist_deg: 0.0,
                },
                ProfileStation {
                    t: 0.5,
                    profile: SweepProfile::Circle,
                    scale: [0.85, 0.85],
                    twist_deg: 45.0,
                },
                ProfileStation {
                    t: 1.0,
                    profile: SweepProfile::Polygon2D {
                        verts: vec![
                            [0.0, 1.0],
                            [0.95, 0.31],
                            [0.59, -0.81],
                            [-0.59, -0.81],
                            [-0.95, 0.31],
                        ],
                    },
                    scale: [1.05, 1.05],
                    twist_deg: 90.0,
                },
            ],
            ring_step: 0.08,
            radial_segments: 12,
            cap_ends: true,
            ..Default::default()
        };
        let mat = PixelMaterialComp {
            color: [215, 115, 90],
            ..Default::default()
        };
        let loft_splats = bake_spline_sweep_direct(&spline, &sweep, &mat, 1);
        assert!(
            loft_splats.len() >= 100,
            "Multi-profile SplineSweepComp lofting must bake splats, got {}",
            loft_splats.len()
        );
    }

    #[test]
    fn fine_5mm_bake_large_adaptive_guard_and_malformed_safety() {
        use crate::scene_script::SolidNode;
        use crate::sdf::SdfShape;

        let make_box = |name: &str, pos: [f32; 3], half: [f32; 3]| SolidNode {
            name: name.into(),
            shape: SdfShape::Box { half_extents: half },
            pos,
            rot_deg: [0.0; 3],
            scale: [1.0; 3],
            op: CsgOp::Union,
            modifiers: vec![],
            color: [220, 210, 200],
            ramp_id: 0,
            kind_id: 1,
            footprint: FootprintShape::HardDisc,
            splat_scale: 0.72,
            anisotropy: 0.28,
            density: 1.0,
            color_noise: 0.0,
            jitter: 0.0,
            anim_mode: AnimMode::Static,
            anim_speed: 0.0,
            anim_range: 0.0,
        };

        // 1. Small 4cm character detail part bakes cleanly at exact 5mm (0.005) without coarsening
        let fine_script = SceneScript {
            name: "tiny_eye".into(),
            default_res: 0.005,
            default_palette: None,
            background: [0.0; 3],
            solids: vec![SolidNode {
                shape: SdfShape::Sphere { radius: 0.04 },
                ..make_box("eye", [0.0; 3], [0.04; 3])
            }],
            emitters: vec![],
        };
        let (fine_wb, fine_stats) = bake_scene_script_with_stats(&fine_script, Some(0.005));
        let (coarse_wb, _) = bake_scene_script_with_stats(&fine_script, Some(0.035));
        assert!(!fine_stats.adaptive_coarsened);
        assert!((fine_stats.effective_res - 0.005).abs() < 1e-6);
        assert!(
            fine_wb.splats.len() > coarse_wb.splats.len() * 5,
            "5mm bake ({}) must be much denser than 35mm bake ({})",
            fine_wb.splats.len(),
            coarse_wb.splats.len()
        );
        for s in &fine_wb.splats {
            assert!(s.position().is_finite());
        }

        // 2. Large 30m building requesting 5mm triggers adaptive coarsening (no OOM, no boundary truncation!)
        let big_script = SceneScript {
            name: "big_hall".into(),
            default_res: 0.005,
            default_palette: None,
            background: [0.0; 3],
            solids: vec![make_box("hall", [0.0; 3], [15.0, 5.0, 10.0])],
            emitters: vec![],
        };
        let (big_wb, big_stats) = bake_scene_script_with_stats(&big_script, Some(0.005));
        assert!(big_stats.adaptive_coarsened);
        assert!(big_stats.effective_res > 0.15);
        assert!(!big_wb.splats.is_empty());
        assert!(big_wb.bounds_min.x <= -14.5 && big_wb.bounds_max.x >= 14.5);

        // 3. Malformed NaN / Inf solid must not panic
        let mut bad = make_box("nan_box", [f32::NAN, 0.0, f32::INFINITY], [1.0; 3]);
        bad.scale = [f32::INFINITY, 1.0, 1.0];
        let bad_script = SceneScript {
            name: "malformed".into(),
            default_res: f32::NAN,
            default_palette: None,
            background: [0.0; 3],
            solids: vec![bad],
            emitters: vec![],
        };
        let (bad_wb, bad_stats) = bake_scene_script_with_stats(&bad_script, Some(f32::NAN));
        assert!(bad_stats.effective_res.is_finite());
        assert!(bad_wb.splats.is_empty());
    }
}
