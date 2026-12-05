//! Ink Studio-inspired surface sampler (`TriangleMesh -> SplatGpu`) and inverse micro-mesh
//! generator (`SplatGpu -> TriangleMesh`) for universal `.glb`/`.gltf`/`.obj` interoperability.

use crate::codecs::{AssetImportOptions, CoordSystem, convert_pos, splat_to_gaussian};
use engine_splat::types::{
    AnimMode, FootprintShape, SplatGpu, WorldBuffer, covariance_from_basis,
    pack_kind_footprint_mat, tangent_basis,
};
use glam::{Mat3, Vec2, Vec3};

/// Decoded RGBA8 image buffer used for UV texture sampling during mesh-to-splat baking.
#[derive(Clone, Debug)]
pub struct TextureImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl TextureImage {
    /// Decode any supported raster image format (PNG, JPEG, WebP, BMP) into RGBA8.
    pub fn from_image_bytes(bytes: &[u8]) -> Result<Self, String> {
        let img = image::load_from_memory(bytes)
            .map_err(|e| format!("Failed to decode image texture: {e}"))?
            .to_rgba8();
        Ok(Self {
            width: img.width(),
            height: img.height(),
            rgba: img.into_raw(),
        })
    }

    pub fn from_png_bytes(bytes: &[u8]) -> Result<Self, String> {
        let img = image::load_from_memory_with_format(bytes, image::ImageFormat::Png)
            .map_err(|e| format!("Failed to decode PNG texture: {e}"))?
            .to_rgba8();
        Ok(Self {
            width: img.width(),
            height: img.height(),
            rgba: img.into_raw(),
        })
    }

    /// Bilinear repeat-wrapped sample at normalized `(u, v)` returning linear/sRGB `[r, g, b, a]` in `0..=1`.
    pub fn sample_uv(&self, uv: Vec2) -> [f32; 4] {
        let Some(min_bytes) = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(4))
        else {
            return [1.0; 4];
        };
        if self.width == 0 || self.height == 0 || self.rgba.len() < min_bytes {
            return [1.0; 4];
        }
        let u = if uv.x.is_finite() { uv.x.rem_euclid(1.0) } else { 0.0 };
        let v = if uv.y.is_finite() { uv.y.rem_euclid(1.0) } else { 0.0 };
        let fx = u * (self.width as f32 - 1.0).max(0.0);
        let fy = v * (self.height as f32 - 1.0).max(0.0);
        let x0 = (fx.floor() as u32).min(self.width - 1);
        let y0 = (fy.floor() as u32).min(self.height - 1);
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let fetch = |x: u32, y: u32| -> [f32; 4] {
            let idx = ((y * self.width + x) * 4) as usize;
            [
                self.rgba[idx] as f32 / 255.0,
                self.rgba[idx + 1] as f32 / 255.0,
                self.rgba[idx + 2] as f32 / 255.0,
                self.rgba[idx + 3] as f32 / 255.0,
            ]
        };
        let c00 = fetch(x0, y0);
        let c10 = fetch(x1, y0);
        let c01 = fetch(x0, y1);
        let c11 = fetch(x1, y1);
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = top + (bot - top) * ty;
        }
        out
    }
}

/// Generic indexed triangle mesh primitive in SplaX Y-up space ready for surface splat baking.
#[derive(Clone, Debug, Default)]
pub struct MeshPrimitive {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Optional per-vertex world-space tangents `[tx, ty, tz, handedness_w]` (`TANGENT`).
    pub tangents: Vec<[f32; 4]>,
    pub uvs: Vec<Vec2>,
    pub colors: Vec<[f32; 4]>,
    /// Optional per-vertex 4-bone joint indices (`JOINTS_0`).
    pub joints: Vec<[u16; 4]>,
    /// Optional per-vertex 4-bone skinning weights (`WEIGHTS_0`).
    pub weights: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub base_color: [f32; 4],
    pub texture: Option<TextureImage>,
    /// Optional tangent-space normal map (`normalTexture`).
    pub normal_texture: Option<TextureImage>,
    /// Normal map perturbation scale (`0.0` defaults to `1.0`).
    pub normal_scale: f32,
    /// Optional emissive mask/color texture (`emissiveTexture`).
    pub emissive_texture: Option<TextureImage>,
    /// Local GPU material table slot written into per-splat `local_mat_slot` (11-bit).
    pub material_slot: u16,
    /// Optional secondary material slot used for bright texels when `emissive_texture` is present.
    pub emissive_material_slot: Option<u16>,
}

/// Merge 3 vertices' 4-bone skinning influences with barycentric weights into the top-4 normalized pair.
fn blend_triangle_skin_weights(
    j0: [u16; 4],
    w0: [f32; 4],
    j1: [u16; 4],
    w1: [f32; 4],
    j2: [u16; 4],
    w2: [f32; 4],
    b0: f32,
    b1: f32,
    b2: f32,
) -> ([u16; 4], [f32; 4]) {
    let mut accum = [(0u16, 0.0f32); 12];
    let mut len = 0usize;
    let inputs = [(j0, w0, b0), (j1, w1, b1), (j2, w2, b2)];
    for (joints, weights, bary) in inputs {
        if !(bary.is_finite() && bary > 0.0) {
            continue;
        }
        for k in 0..4 {
            let w = weights[k];
            if !(w.is_finite() && w > 1e-6) {
                continue;
            }
            let contrib = w * bary;
            let joint = joints[k];
            if let Some(slot) = accum[..len].iter_mut().find(|(j, _)| *j == joint) {
                slot.1 += contrib;
            } else if len < 12 {
                accum[len] = (joint, contrib);
                len += 1;
            }
        }
    }
    if len == 0 {
        return ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]);
    }
    accum[..len].sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut out_j = [0u16; 4];
    let mut out_w = [0.0f32; 4];
    let mut sum = 0.0f32;
    let take = len.min(4);
    for i in 0..take {
        out_j[i] = accum[i].0;
        out_w[i] = accum[i].1;
        sum += accum[i].1;
    }
    if sum > 1e-6 {
        for w in &mut out_w[..take] {
            *w /= sum;
        }
    } else {
        out_w = [1.0, 0.0, 0.0, 0.0];
    }
    (out_j, out_w)
}

/// Compute a triangle's geometric tangent + handedness from position/UV deltas when `TANGENT` is absent.
fn triangle_uv_tangent(p0: Vec3, p1: Vec3, p2: Vec3, uv0: Vec2, uv1: Vec2, uv2: Vec2) -> Option<(Vec3, f32)> {
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let duv1 = uv1 - uv0;
    let duv2 = uv2 - uv0;
    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    if !det.is_finite() || det.abs() < 1e-8 {
        return None;
    }
    let inv = 1.0 / det;
    let t = (e1 * duv2.y - e2 * duv1.y) * inv;
    let b = (e2 * duv1.x - e1 * duv2.x) * inv;
    let t_norm = t.normalize_or_zero();
    if t_norm.length_squared() < 1e-4 {
        return None;
    }
    let face_n = e1.cross(e2).normalize_or_zero();
    let sign = if face_n.cross(t_norm).dot(b) < 0.0 { -1.0 } else { 1.0 };
    Some((t_norm, sign))
}

/// Bake one or more `MeshPrimitive`s into a stylized or soft-Gaussian `WorldBuffer` using
/// deterministic area-weighted low-discrepancy surface sampling (R2 quasirandom sequence).
pub fn bake_mesh_primitives_to_splats(
    name: impl Into<String>,
    primitives: &[MeshPrimitive],
    opts: &AssetImportOptions,
) -> Result<WorldBuffer, String> {
    let s_opts = opts.sanitized();

    // Compute total surface area and AABB across all valid triangles
    let mut total_area = 0.0f64;
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);
    let mut total_tris = 0usize;

    for prim in primitives {
        let tri_count = prim.indices.len() / 3;
        for t in 0..tri_count {
            let i0 = prim.indices[t * 3] as usize;
            let i1 = prim.indices[t * 3 + 1] as usize;
            let i2 = prim.indices[t * 3 + 2] as usize;
            if i0 >= prim.positions.len() || i1 >= prim.positions.len() || i2 >= prim.positions.len() {
                continue;
            }
            let p0 = prim.positions[i0];
            let p1 = prim.positions[i1];
            let p2 = prim.positions[i2];
            if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
                continue;
            }
            let area = 0.5 * (p1 - p0).cross(p2 - p0).length() as f64;
            if area.is_finite() && area > 1e-10 {
                bmin = bmin.min(p0).min(p1).min(p2);
                bmax = bmax.max(p0).max(p1).max(p2);
                total_area += area;
                total_tris += 1;
            }
        }
    }

    if total_tris == 0 || total_area <= 1e-10 {
        return Err("Mesh contains zero valid non-degenerate triangles".to_string());
    }

    let diag = (bmax - bmin).length().max(0.05);
    let max_splats = s_opts.max_splats.max(64) as usize;
    let base_res = s_opts.res.unwrap_or_else(|| (diag / 48.0).clamp(0.015, 0.25));
    let area_per_splat_req = (base_res as f64) * (base_res as f64);
    let desired_total = ((total_area / area_per_splat_req).ceil() as usize).clamp(total_tris.min(max_splats), max_splats);
    let effective_res = ((total_area / desired_total.max(1) as f64).sqrt() as f32).max(base_res * 0.75);

    let radius_tangent = effective_res * if s_opts.stylize_pixel { 0.62 } else { 0.72 };
    let radius_normal = (effective_res * 0.22).max(1e-4);
    let footprint = if s_opts.stylize_pixel {
        FootprintShape::HardDisc
    } else {
        FootprintShape::SoftGaussian
    };

    // R2 quasi-random 2D sequence constants for uniform triangle sampling
    const G: f64 = 1.324717957244746;
    const A1: f64 = 1.0 / G;
    const A2: f64 = 1.0 / (G * G);

    let any_skinned = primitives.iter().any(|p| {
        p.joints.len() == p.positions.len()
            && p.weights.len() == p.positions.len()
            && !p.joints.is_empty()
    });
    let mut splats = Vec::with_capacity(desired_total.min(max_splats));
    let mut skin_weights: Vec<([u16; 4], [f32; 4])> = if any_skinned {
        Vec::with_capacity(desired_total.min(max_splats))
    } else {
        Vec::new()
    };
    let mut area_remainder = 0.0f64;
    let target_area_per_splat = total_area / (desired_total.max(1) as f64);
    let mut sample_idx = 0u64;

    for (prim_idx, prim) in primitives.iter().enumerate() {
        let tri_count = prim.indices.len() / 3;
        let has_nrm = prim.normals.len() == prim.positions.len();
        let has_tan = prim.tangents.len() == prim.positions.len();
        let has_uv = prim.uvs.len() == prim.positions.len();
        let has_col = prim.colors.len() == prim.positions.len();
        let has_skin = prim.joints.len() == prim.positions.len()
            && prim.weights.len() == prim.positions.len()
            && !prim.joints.is_empty();
        let nrm_scale = if prim.normal_scale.is_finite() && prim.normal_scale > 0.0 {
            prim.normal_scale
        } else {
            1.0
        };

        for t in 0..tri_count {
            if splats.len() >= max_splats {
                break;
            }
            let i0 = prim.indices[t * 3] as usize;
            let i1 = prim.indices[t * 3 + 1] as usize;
            let i2 = prim.indices[t * 3 + 2] as usize;
            if i0 >= prim.positions.len() || i1 >= prim.positions.len() || i2 >= prim.positions.len() {
                continue;
            }
            let p0 = prim.positions[i0];
            let p1 = prim.positions[i1];
            let p2 = prim.positions[i2];
            if !p0.is_finite() || !p1.is_finite() || !p2.is_finite() {
                continue;
            }
            let face_cross = (p1 - p0).cross(p2 - p0);
            let area = 0.5 * face_cross.length() as f64;
            if !area.is_finite() || area <= 1e-10 {
                continue;
            }
            let face_n = face_cross.normalize_or_zero();

            area_remainder += area;
            let count = (area_remainder / target_area_per_splat).floor() as usize;
            let emit_n = if count == 0 && total_tris <= max_splats && splats.len() < max_splats {
                // Ensure tiny feature triangles in low-poly models are never dropped completely
                area_remainder = (area_remainder - target_area_per_splat).max(0.0);
                1
            } else {
                area_remainder -= (count as f64) * target_area_per_splat;
                count
            };

            let safe_nrm = |idx: usize| -> Vec3 {
                if has_nrm {
                    let v = prim.normals[idx];
                    let lsq = v.length_squared();
                    if v.is_finite() && lsq.is_finite() && lsq > 1e-6 {
                        return v / lsq.sqrt();
                    }
                }
                face_n
            };
            let n0 = safe_nrm(i0);
            let n1 = safe_nrm(i1);
            let n2 = safe_nrm(i2);

            let uv0 = if has_uv { prim.uvs[i0] } else { Vec2::ZERO };
            let uv1 = if has_uv { prim.uvs[i1] } else { Vec2::ZERO };
            let uv2 = if has_uv { prim.uvs[i2] } else { Vec2::ZERO };

            let c0 = if has_col { prim.colors[i0] } else { [1.0; 4] };
            let c1 = if has_col { prim.colors[i1] } else { [1.0; 4] };
            let c2 = if has_col { prim.colors[i2] } else { [1.0; 4] };

            let tri_tan = if !has_tan && prim.normal_texture.is_some() && has_uv {
                triangle_uv_tangent(p0, p1, p2, uv0, uv1, uv2)
            } else {
                None
            };

            for k in 0..emit_n {
                if splats.len() >= max_splats {
                    break;
                }
                let (b0, b1, b2) = if emit_n == 1 && k == 0 {
                    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                } else {
                    sample_idx = sample_idx.wrapping_add(1);
                    let r1 = ((0.5 + A1 * (sample_idx as f64)).fract()) as f32;
                    let r2 = ((0.5 + A2 * (sample_idx as f64)).fract()) as f32;
                    let sr1 = r1.sqrt();
                    (1.0 - sr1, sr1 * (1.0 - r2), sr1 * r2)
                };

                let pos = p0 * b0 + p1 * b1 + p2 * b2;
                let mut n = (n0 * b0 + n1 * b1 + n2 * b2).normalize_or_zero();
                if n.length_squared() < 1e-4 {
                    n = if face_n.length_squared() > 1e-4 { face_n } else { Vec3::Y };
                }

                let uv = uv0 * b0 + uv1 * b1 + uv2 * b2;

                // Apply tangent-space normal map perturbation when provided
                if let Some(ref ntex) = prim.normal_texture {
                    let ns = ntex.sample_uv(uv);
                    let ts = Vec3::new(
                        (ns[0] * 2.0 - 1.0) * nrm_scale,
                        (ns[1] * 2.0 - 1.0) * nrm_scale,
                        (ns[2] * 2.0 - 1.0).max(0.05),
                    )
                    .normalize_or_zero();
                    if ts.length_squared() > 1e-4 {
                        let (tan_dir, handedness) = if has_tan {
                            let t0 = prim.tangents[i0];
                            let t1 = prim.tangents[i1];
                            let t2 = prim.tangents[i2];
                            let tv = Vec3::new(
                                t0[0] * b0 + t1[0] * b1 + t2[0] * b2,
                                t0[1] * b0 + t1[1] * b1 + t2[1] * b2,
                                t0[2] * b0 + t1[2] * b1 + t2[2] * b2,
                            );
                            let h = if (t0[3] * b0 + t1[3] * b1 + t2[3] * b2) < 0.0 {
                                -1.0
                            } else {
                                1.0
                            };
                            (tv, h)
                        } else if let Some((tv, h)) = tri_tan {
                            (tv, h)
                        } else {
                            (tangent_basis(n).0, 1.0)
                        };
                        let t_ortho = (tan_dir - n * tan_dir.dot(n)).normalize_or_zero();
                        let t_vec = if t_ortho.length_squared() > 1e-4 {
                            t_ortho
                        } else {
                            tangent_basis(n).0
                        };
                        let b_vec = n.cross(t_vec).normalize_or_zero() * handedness;
                        let perturbed = (t_vec * ts.x + b_vec * ts.y + n * ts.z).normalize_or_zero();
                        if perturbed.length_squared() > 1e-4 {
                            n = perturbed;
                        }
                    }
                }

                let mut col = [
                    (c0[0] * b0 + c1[0] * b1 + c2[0] * b2) * prim.base_color[0],
                    (c0[1] * b0 + c1[1] * b1 + c2[1] * b2) * prim.base_color[1],
                    (c0[2] * b0 + c1[2] * b1 + c2[2] * b2) * prim.base_color[2],
                    (c0[3] * b0 + c1[3] * b1 + c2[3] * b2) * prim.base_color[3],
                ];
                if let Some(ref tex) = prim.texture {
                    let tc = tex.sample_uv(uv);
                    for i in 0..4 {
                        col[i] *= tc[i];
                    }
                }
                if col[3] < 0.05 {
                    continue;
                }

                let mut local_mat_slot = prim.material_slot;
                if let Some(ref etex) = prim.emissive_texture {
                    let ec = etex.sample_uv(uv);
                    let peak = ec[0].max(ec[1]).max(ec[2]);
                    if peak > 0.08 {
                        if let Some(em_slot) = prim.emissive_material_slot {
                            local_mat_slot = em_slot;
                        }
                        col[0] = col[0].max(ec[0]);
                        col[1] = col[1].max(ec[1]);
                        col[2] = col[2].max(ec[2]);
                    }
                }

                let rgb = [
                    (col[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (col[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (col[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                ];
                let (t1, t2) = tangent_basis(n);
                let cov = covariance_from_basis(t1, t2, n, radius_tangent, radius_tangent, radius_normal);
                let kind_id = ((prim_idx % 250) + 1) as u16;
                let seed = (splats.len() & 0xFF) as u8;

                let mut sp = SplatGpu::new(
                    pos,
                    col[3].clamp(0.05, 1.0),
                    cov,
                    rgb,
                    0,
                    kind_id,
                    footprint,
                    seed,
                    n,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
                if local_mat_slot > 0 {
                    sp.cov1_kind[3] = pack_kind_footprint_mat(kind_id, footprint, seed, local_mat_slot);
                }
                splats.push(sp);
                if any_skinned {
                    if has_skin {
                        skin_weights.push(blend_triangle_skin_weights(
                            prim.joints[i0],
                            prim.weights[i0],
                            prim.joints[i1],
                            prim.weights[i1],
                            prim.joints[i2],
                            prim.weights[i2],
                            b0,
                            b1,
                            b2,
                        ));
                    } else {
                        skin_weights.push(([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]));
                    }
                }
            }
        }
    }

    if splats.is_empty() {
        return Err("Mesh surface sampling produced 0 visible splats".to_string());
    }
    let mut wb = WorldBuffer::from_splats(name, splats);
    wb.skin_weights = skin_weights;
    Ok(wb)
}

/// Exported universal triangle mesh buffers built from a slice of `SplatGpu`
/// (each splat becomes an oriented 6-vertex, 8-triangle ellipsoid octahedron matching its
/// exact 3D principal axes and sRGB color so Blender/Unity/Godot/OS viewers render accurately).
#[derive(Clone, Debug)]
pub struct ExportedMeshBuffers {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors_rgba: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub min_pos: [f32; 3],
    pub max_pos: [f32; 3],
}

/// Convert `splats` into an oriented, vertex-colored universal triangle mesh (`6 verts / 8 tris` per splat).
pub fn splats_to_export_mesh(splats: &[SplatGpu], coord: CoordSystem) -> ExportedMeshBuffers {
    // Cap at 150k splats (~900k verts) if exporting huge clouds to mesh so indices stay valid u32
    let stride = (splats.len() / 150_000).max(1);
    let count = splats.len().div_ceil(stride);
    let mut positions = Vec::with_capacity(count * 6);
    let mut normals = Vec::with_capacity(count * 6);
    let mut colors_rgba = Vec::with_capacity(count * 6);
    let mut indices = Vec::with_capacity(count * 24);
    let mut bmin = Vec3::splat(f32::INFINITY);
    let mut bmax = Vec3::splat(f32::NEG_INFINITY);

    const OCT_DIRS: [Vec3; 6] = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    const OCT_TRIS: [[u32; 3]; 8] = [
        [0, 2, 4],
        [4, 2, 1],
        [1, 2, 5],
        [5, 2, 0],
        [4, 3, 0],
        [1, 3, 4],
        [5, 3, 1],
        [0, 3, 5],
    ];

    for (idx, s) in splats.iter().enumerate() {
        if idx % stride != 0 {
            continue;
        }
        let (pos, sc, q, rgb, op) = splat_to_gaussian(s, CoordSystem::SplaxYUp);
        let p_out = convert_pos(pos, coord);
        let rot = Mat3::from_quat(q);
        // Scale factor ~1.35× sigma gives cohesive watertight pixel-art appearance in external viewers
        let sx = (sc.x * 1.35).clamp(0.005, 5.0);
        let sy = (sc.y * 1.35).clamp(0.005, 5.0);
        let sz = (sc.z * 1.35).clamp(0.005, 5.0);
        let col = [
            srgb_u8_to_linear(rgb[0]),
            srgb_u8_to_linear(rgb[1]),
            srgb_u8_to_linear(rgb[2]),
            op.clamp(0.05, 1.0),
        ];

        let base = positions.len() as u32;
        for d in OCT_DIRS {
            let local = Vec3::new(d.x * sx, d.y * sy, d.z * sz);
            let wp = p_out + convert_pos(rot * local, coord);
            let wn = convert_pos((rot * d).normalize_or_zero(), coord).normalize_or_zero();
            bmin = bmin.min(wp);
            bmax = bmax.max(wp);
            positions.push(wp.to_array());
            normals.push(if wn.length_squared() > 1e-4 { wn.to_array() } else { [0.0, 1.0, 0.0] });
            colors_rgba.push(col);
        }
        for tri in OCT_TRIS {
            indices.push(base + tri[0]);
            indices.push(base + tri[1]);
            indices.push(base + tri[2]);
        }
    }

    if !bmin.is_finite() {
        bmin = Vec3::ZERO;
        bmax = Vec3::ZERO;
    }

    ExportedMeshBuffers {
        positions,
        normals,
        colors_rgba,
        indices,
        min_pos: bmin.to_array(),
        max_pos: bmax.to_array(),
    }
}

#[inline]
pub fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = v as f32 / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb_u8(l: f32) -> u8 {
    let c = l.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}
