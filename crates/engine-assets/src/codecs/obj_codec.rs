//! Pure-Rust Wavefront `.obj` (+ `.mtl` diffuse color & PNG `map_Kd` texture) bidirectional codec.

use crate::codecs::mesh_to_splats::{
    MeshPrimitive, TextureBinding, TextureImage, bake_mesh_primitives_to_splats, linear_to_srgb_u8,
    splats_to_export_mesh,
};
use crate::codecs::{AssetImportOptions, CoordSystem, convert_pos};
use engine_splat::types::{SplatGpu, WorldBuffer};
use glam::{Vec2, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

#[derive(Clone, Debug)]
struct ObjMaterial {
    kd: [f32; 4],
    texture: Option<TextureBinding>,
}

impl Default for ObjMaterial {
    fn default() -> Self {
        Self {
            kd: [0.85, 0.85, 0.85, 1.0],
            texture: None,
        }
    }
}

/// Decode a Wavefront `.obj` buffer (optionally resolving companion `.mtl` & PNG textures in `opts.base_dir`)
/// and sample its surfaces into Pixel-GS splats.
pub fn decode_obj(
    name: impl Into<String>,
    bytes: &[u8],
    opts: &AssetImportOptions,
) -> Result<WorldBuffer, String> {
    let text =
        std::str::from_utf8(bytes).map_err(|e| format!("Invalid UTF-8 in .obj file: {e}"))?;
    let coord = opts.coord_system.resolve_for(crate::codecs::AssetFormat::Obj);

    let mut positions: Vec<Vec3> = Vec::new();
    let mut vert_colors: Vec<[f32; 4]> = Vec::new();
    let mut has_any_vert_color = false;
    let mut normals: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<Vec2> = Vec::new();

    let mut materials: HashMap<String, ObjMaterial> = HashMap::new();
    let mut current_mat = String::new();

    // Per-material vertex/index buckets in BTreeMap for 100% deterministic multi-material ordering
    let mut buckets: BTreeMap<String, MeshPrimitive> = BTreeMap::new();

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "v" => {
                let nums: Vec<f32> = parts.filter_map(|t| t.parse::<f32>().ok()).collect();
                if nums.len() >= 3 {
                    let p = convert_pos(Vec3::new(nums[0], nums[1], nums[2]), coord);
                    positions.push(p);
                    if nums.len() >= 6 {
                        has_any_vert_color = true;
                        let r = if nums[3] > 1.0 { nums[3] / 255.0 } else { nums[3] };
                        let g = if nums[4] > 1.0 { nums[4] / 255.0 } else { nums[4] };
                        let b = if nums[5] > 1.0 { nums[5] / 255.0 } else { nums[5] };
                        vert_colors.push([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0]);
                    } else {
                        vert_colors.push([1.0, 1.0, 1.0, 1.0]);
                    }
                }
            }
            "vn" => {
                let nums: Vec<f32> = parts.filter_map(|t| t.parse::<f32>().ok()).collect();
                if nums.len() >= 3 {
                    normals.push(convert_pos(Vec3::new(nums[0], nums[1], nums[2]), coord).normalize_or_zero());
                }
            }
            "vt" => {
                let nums: Vec<f32> = parts.filter_map(|t| t.parse::<f32>().ok()).collect();
                if nums.len() >= 2 {
                    // Flip V from OBJ bottom-left to PNG top-left
                    uvs.push(Vec2::new(nums[0], 1.0 - nums[1]));
                }
            }
            "mtllib" => {
                let mtl_rel = line.strip_prefix("mtllib").unwrap_or("").trim();
                if !mtl_rel.is_empty() {
                    load_mtl_sidecar(mtl_rel, opts, &mut materials);
                }
            }
            "usemtl" => {
                current_mat = line.strip_prefix("usemtl").unwrap_or("").trim().to_string();
            }
            "f" => {
                let mut face_verts: Vec<(usize, Option<usize>, Option<usize>)> = Vec::new();
                for tok in parts {
                    let segs: Vec<&str> = tok.split('/').collect();
                    let Some(vi) = parse_obj_index(segs.first().copied().unwrap_or(""), positions.len()) else {
                        continue;
                    };
                    let ti = segs
                        .get(1)
                        .and_then(|s| parse_obj_index(s, uvs.len()));
                    let ni = segs
                        .get(2)
                        .and_then(|s| parse_obj_index(s, normals.len()));
                    face_verts.push((vi, ti, ni));
                }
                if face_verts.len() < 3 {
                    continue;
                }
                let mat = materials.get(&current_mat).cloned().unwrap_or_default();
                let bucket = buckets.entry(current_mat.clone()).or_insert_with(|| MeshPrimitive {
                    base_color: if has_any_vert_color && !materials.contains_key(&current_mat) {
                        [1.0, 1.0, 1.0, 1.0]
                    } else {
                        mat.kd
                    },
                    texture: mat.texture.clone(),
                    ..MeshPrimitive::default()
                });

                // Fan triangulation for triangles, quads, and convex n-gons
                for k in 1..(face_verts.len() - 1) {
                    let tri = [face_verts[0], face_verts[k], face_verts[k + 1]];
                    for (vi, ti, ni) in tri {
                        let out_idx = bucket.positions.len() as u32;
                        bucket.positions.push(positions[vi]);
                        bucket.normals.push(
                            ni.and_then(|idx| normals.get(idx).copied())
                                .unwrap_or(Vec3::ZERO),
                        );
                        bucket.uvs.push(
                            ti.and_then(|idx| uvs.get(idx).copied())
                                .unwrap_or(Vec2::ZERO),
                        );
                        bucket.colors.push(
                            vert_colors.get(vi).copied().unwrap_or([1.0; 4]),
                        );
                        bucket.indices.push(out_idx);
                    }
                }
            }
            _ => {}
        }
    }

    let mut prims: Vec<MeshPrimitive> = buckets
        .into_values()
        .filter(|p| p.indices.len() >= 3)
        .collect();
    if prims.is_empty() {
        return Err("OBJ file contains zero valid triangle faces".to_string());
    }
    // Sort deterministically so HashMap iteration order never causes non-deterministic splats
    prims.sort_by_key(|p| (p.indices.len(), p.positions.len()));
    bake_mesh_primitives_to_splats(name, &prims, opts)
}

fn parse_obj_index(tok: &str, len: usize) -> Option<usize> {
    let t = tok.trim();
    if t.is_empty() || len == 0 {
        return None;
    }
    let idx = t.parse::<isize>().ok()?;
    if idx > 0 {
        let z = (idx - 1) as usize;
        if z < len { Some(z) } else { None }
    } else if idx < 0 {
        let z = len as isize + idx;
        if z >= 0 && (z as usize) < len {
            Some(z as usize)
        } else {
            None
        }
    } else {
        None
    }
}

fn load_mtl_sidecar(
    mtl_rel: &str,
    opts: &AssetImportOptions,
    out: &mut HashMap<String, ObjMaterial>,
) {
    let Ok(bytes) = opts.read_sidecar_bytes(mtl_rel) else {
        return;
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return;
    };
    let mtl_rel_norm = mtl_rel.replace('\\', "/");
    let mtl_sub_dir = mtl_rel_norm
        .rsplit_once('/')
        .map(|(d, _)| d)
        .unwrap_or("");
    let mut cur_name: Option<String> = None;
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "newmtl" => {
                let nm = line.strip_prefix("newmtl").unwrap_or("").trim().to_string();
                if !nm.is_empty() {
                    out.entry(nm.clone()).or_default();
                    cur_name = Some(nm);
                }
            }
            "Kd" => {
                if let Some(ref nm) = cur_name {
                    let nums: Vec<f32> = parts.filter_map(|t| t.parse::<f32>().ok()).collect();
                    if nums.len() >= 3 {
                        if let Some(m) = out.get_mut(nm) {
                            m.kd[0] = nums[0].clamp(0.0, 1.0);
                            m.kd[1] = nums[1].clamp(0.0, 1.0);
                            m.kd[2] = nums[2].clamp(0.0, 1.0);
                        }
                    }
                }
            }
            "d" => {
                if let Some(ref nm) = cur_name {
                    if let Some(a) = parts.next().and_then(|t| t.parse::<f32>().ok()) {
                        if let Some(m) = out.get_mut(nm) {
                            m.kd[3] = a.clamp(0.0, 1.0);
                        }
                    }
                }
            }
            "map_Kd" => {
                if let Some(nm) = cur_name.as_ref() {
                    let tex_rel = line.strip_prefix("map_Kd").unwrap_or("").trim();
                    let rel_from_obj = if mtl_sub_dir.is_empty() {
                        tex_rel.to_string()
                    } else {
                        format!("{mtl_sub_dir}/{}", tex_rel.trim_start_matches("./"))
                    };
                    if let Ok(png_bytes) = opts.read_sidecar_bytes(&rel_from_obj) {
                        if let Ok(tex) = TextureImage::from_image_bytes_resized(&png_bytes, opts.max_texture_dim) {
                            if let Some(m) = out.get_mut(nm) {
                                m.texture = Some(TextureBinding::from_image(tex));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// Export `splats` as a standard Wavefront `.obj` triangle mesh (with sRGB vertex color extension
/// `v x y z r g b` supported by Blender, MeshLab, and SplaX).
pub fn encode_obj(splats: &[SplatGpu], coord: CoordSystem) -> Vec<u8> {
    let mesh = splats_to_export_mesh(splats, coord);
    let mut s = String::with_capacity(mesh.positions.len() * 48 + mesh.indices.len() * 12);
    s.push_str("# Exported by SplaX Engine\no SplaXExport\n");
    for (p, c) in mesh.positions.iter().zip(mesh.colors_rgba.iter()) {
        let r = linear_to_srgb_u8(c[0]) as f32 / 255.0;
        let g = linear_to_srgb_u8(c[1]) as f32 / 255.0;
        let b = linear_to_srgb_u8(c[2]) as f32 / 255.0;
        let _ = writeln!(s, "v {:.5} {:.5} {:.5} {:.4} {:.4} {:.4}", p[0], p[1], p[2], r, g, b);
    }
    for n in &mesh.normals {
        let _ = writeln!(s, "vn {:.4} {:.4} {:.4}", n[0], n[1], n[2]);
    }
    for tri in mesh.indices.chunks_exact(3) {
        let a = tri[0] + 1;
        let b = tri[1] + 1;
        let c = tri[2] + 1;
        let _ = writeln!(s, "f {a}//{a} {b}//{b} {c}//{c}");
    }
    s.into_bytes()
}
