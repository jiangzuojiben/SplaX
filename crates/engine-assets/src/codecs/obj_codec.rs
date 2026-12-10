//! Pure-Rust Wavefront `.obj` (+ full PBR `.mtl`: `Kd`, `map_Kd`, `map_Bump`/`bump`, `Ke`/`map_Ke`,
//! `Ks`/`Ns`/`Pr`/`Pm`, `d`/`Tr`/`map_d`, and `o`/`g` outline groups) bidirectional codec.

use crate::codecs::mesh_to_splats::{
    AlphaMode, ExportedMeshBuffers, MeshPrimitive, TextureBinding, TextureImage,
    bake_mesh_primitives_to_splats, linear_to_srgb_u8, splats_to_export_mesh, srgb_f32_to_linear,
};
use crate::codecs::{AssetImportOptions, CoordSystem, convert_pos};
use engine_splat::types::{FootprintShape, MaterialGpu, SplatGpu, WorldBuffer};
use glam::{Vec2, Vec3};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

#[derive(Clone, Debug)]
struct ObjMaterial {
    /// Linear base color RGB + alpha (`d` or `1 - Tr`).
    kd_linear: [f32; 4],
    /// Linear emissive factor (`Ke`).
    ke_linear: [f32; 3],
    metallic: f32,
    roughness: f32,
    normal_scale: f32,
    texture: Option<TextureBinding>,
    normal_texture: Option<TextureBinding>,
    emissive_texture: Option<TextureBinding>,
    alpha_texture: Option<TextureBinding>,
}

impl Default for ObjMaterial {
    fn default() -> Self {
        let lin = srgb_f32_to_linear(0.85);
        Self {
            kd_linear: [lin, lin, lin, 1.0],
            ke_linear: [0.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: 0.58,
            normal_scale: 1.0,
            texture: None,
            normal_texture: None,
            emissive_texture: None,
            alpha_texture: None,
        }
    }
}

/// Decode a Wavefront `.obj` buffer (resolving companion `.mtl` & PBR textures via `opts`)
/// and sample its surfaces into Pixel-GS splats with full per-material `MaterialGpu` table.
pub fn decode_obj(
    name: impl Into<String>,
    bytes: &[u8],
    opts: &AssetImportOptions,
) -> Result<WorldBuffer, String> {
    let text =
        std::str::from_utf8(bytes).map_err(|e| format!("Invalid UTF-8 in .obj file: {e}"))?;
    let coord = opts.coord_system.resolve_for(crate::codecs::AssetFormat::Obj);
    let s_opts = opts.sanitized();

    let mut positions: Vec<Vec3> = Vec::new();
    let mut vert_colors: Vec<[f32; 4]> = Vec::new();
    let mut has_any_vert_color = false;
    let mut normals: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<Vec2> = Vec::new();

    let mut materials: HashMap<String, ObjMaterial> = HashMap::new();
    let mut current_mat = String::new();
    let mut current_group = String::new();

    // Keyed by (material_name, group_name) in BTreeMap for 100% deterministic multi-material ordering.
    let mut buckets: BTreeMap<(String, String), MeshPrimitive> = BTreeMap::new();
    let mut bucket_mat_names: BTreeMap<(String, String), String> = BTreeMap::new();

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
                        vert_colors.push([
                            srgb_f32_to_linear(r.clamp(0.0, 1.0)),
                            srgb_f32_to_linear(g.clamp(0.0, 1.0)),
                            srgb_f32_to_linear(b.clamp(0.0, 1.0)),
                            1.0,
                        ]);
                    } else {
                        vert_colors.push([1.0, 1.0, 1.0, 1.0]);
                    }
                }
            }
            "vn" => {
                let nums: Vec<f32> = parts.filter_map(|t| t.parse::<f32>().ok()).collect();
                if nums.len() >= 3 {
                    normals.push(
                        convert_pos(Vec3::new(nums[0], nums[1], nums[2]), coord)
                            .normalize_or_zero(),
                    );
                }
            }
            "vt" => {
                let nums: Vec<f32> = parts.filter_map(|t| t.parse::<f32>().ok()).collect();
                if nums.len() >= 2 {
                    // Flip V from OBJ bottom-left to PNG top-left
                    uvs.push(Vec2::new(nums[0], 1.0 - nums[1]));
                }
            }
            "o" | "g" => {
                let grp = line[tag.len()..].trim();
                if !grp.is_empty() {
                    current_group = grp.to_string();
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
                    let Some(vi) =
                        parse_obj_index(segs.first().copied().unwrap_or(""), positions.len())
                    else {
                        continue;
                    };
                    let ti = segs.get(1).and_then(|s| parse_obj_index(s, uvs.len()));
                    let ni = segs.get(2).and_then(|s| parse_obj_index(s, normals.len()));
                    face_verts.push((vi, ti, ni));
                }
                if face_verts.len() < 3 {
                    continue;
                }
                let key = (
                    current_mat.clone(),
                    if s_opts.material_outline_groups {
                        current_group.clone()
                    } else {
                        String::new()
                    },
                );
                let mat = materials.get(&current_mat).cloned().unwrap_or_default();
                let mat_defined = materials.contains_key(&current_mat);
                bucket_mat_names
                    .entry(key.clone())
                    .or_insert_with(|| current_mat.clone());
                let bucket = buckets.entry(key).or_insert_with(|| {
                    let alpha_mode = if mat.alpha_texture.is_some() {
                        AlphaMode::Mask
                    } else if mat.kd_linear[3] < 0.99 {
                        AlphaMode::Blend
                    } else {
                        AlphaMode::Opaque
                    };
                    let base_tex = if let (Some(albedo), Some(alpha_t)) =
                        (mat.texture.as_ref(), mat.alpha_texture.as_ref())
                    {
                        Some(merge_alpha_texture(albedo, alpha_t))
                    } else if mat.texture.is_some() {
                        mat.texture.clone()
                    } else {
                        mat.alpha_texture.clone()
                    };
                    MeshPrimitive {
                        base_color: if has_any_vert_color && !mat_defined {
                            [1.0, 1.0, 1.0, 1.0]
                        } else {
                            mat.kd_linear
                        },
                        texture: base_tex,
                        normal_texture: mat.normal_texture.clone(),
                        normal_scale: mat.normal_scale,
                        emissive_texture: mat.emissive_texture.clone(),
                        emissive_factor: mat.ke_linear,
                        metallic_factor: mat.metallic,
                        roughness_factor: mat.roughness,
                        alpha_mode,
                        alpha_cutoff: 0.5,
                        ..MeshPrimitive::default()
                    }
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
                        bucket
                            .colors
                            .push(vert_colors.get(vi).copied().unwrap_or([1.0; 4]));
                        bucket.indices.push(out_idx);
                    }
                }
            }
            _ => {}
        }
    }

    // Build GPU material table when explicit .mtl materials or multiple outline groups exist.
    let footprint = if s_opts.stylize_pixel {
        FootprintShape::HardDisc
    } else {
        FootprintShape::SoftGaussian
    };
    let mut gpu_materials: Vec<MaterialGpu> = Vec::new();
    let has_rich_materials = !materials.is_empty() || (s_opts.material_outline_groups && buckets.len() > 1);
    if has_rich_materials {
        gpu_materials.push(MaterialGpu::default());
    }

    let mut prims: Vec<MeshPrimitive> = Vec::with_capacity(buckets.len());
    for (idx, (key, mut prim)) in buckets.into_iter().enumerate() {
        if prim.indices.len() < 3 {
            continue;
        }
        if has_rich_materials && gpu_materials.len() < 2046 {
            let mat_name = bucket_mat_names.get(&key).map(|s| s.as_str()).unwrap_or("");
            let om = materials.get(mat_name).cloned().unwrap_or_default();
            let outline_id = if s_opts.material_outline_groups {
                ((idx % 250) + 1) as u16
            } else {
                1
            };
            let ke_peak = om.ke_linear[0].max(om.ke_linear[1]).max(om.ke_linear[2]);
            let base_slot = gpu_materials.len() as u16;
            gpu_materials.push(MaterialGpu::from_params(
                [255, 255, 255],
                1.0,
                om.metallic,
                om.roughness,
                0.5,
                1.0,
                if om.emissive_texture.is_some() {
                    [0.0, 0.0, 0.0]
                } else {
                    om.ke_linear
                },
                if om.emissive_texture.is_some() || ke_peak <= 1e-4 {
                    0.0
                } else {
                    1.0
                },
                1,
                0.0,
                0.1,
                [255, 180, 140],
                0.5,
                footprint,
                0,
                outline_id,
                0,
                false,
                false,
                false,
            ));
            prim.material_slot = base_slot;
            if om.emissive_texture.is_some() && gpu_materials.len() < 2047 {
                let em_rgb = if ke_peak > 1e-4 {
                    om.ke_linear
                } else {
                    [1.0, 1.0, 1.0]
                };
                let em_slot = gpu_materials.len() as u16;
                gpu_materials.push(MaterialGpu::from_params(
                    [255, 255, 255],
                    1.0,
                    om.metallic,
                    om.roughness,
                    0.5,
                    1.0,
                    em_rgb,
                    1.5,
                    1,
                    0.0,
                    0.1,
                    [255, 180, 140],
                    0.5,
                    footprint,
                    0,
                    outline_id,
                    0,
                    false,
                    false,
                    false,
                ));
                prim.emissive_material_slot = Some(em_slot);
            }
        }
        prims.push(prim);
    }

    if prims.is_empty() {
        return Err("OBJ file contains zero valid triangle faces".to_string());
    }
    let mut wb = bake_mesh_primitives_to_splats(name, &prims, opts)?;
    if gpu_materials.len() > 1 {
        wb.materials = gpu_materials;
    }
    Ok(wb)
}

/// Merge a separate grayscale `map_d` opacity map into the alpha channel of `map_Kd`.
fn merge_alpha_texture(albedo: &TextureBinding, alpha_tex: &TextureBinding) -> TextureBinding {
    let w = albedo.image.width;
    let h = albedo.image.height;
    let mut rgba = albedo.image.rgba.clone();
    if w > 0 && h > 0 && rgba.len() >= (w as usize) * (h as usize) * 4 {
        for y in 0..h {
            let v = if h > 1 {
                y as f32 / (h - 1) as f32
            } else {
                0.0
            };
            for x in 0..w {
                let u = if w > 1 {
                    x as f32 / (w - 1) as f32
                } else {
                    0.0
                };
                let a_val = alpha_tex.image.sample_uv(Vec2::new(u, v))[0];
                let idx = ((y * w + x) * 4 + 3) as usize;
                let prev = rgba[idx] as f32 / 255.0;
                rgba[idx] = ((prev * a_val).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    TextureBinding::from_image(TextureImage {
        width: w,
        height: h,
        rgba,
    })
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

/// Extract the texture path (and optional `-bm <scale>` bump multiplier) from an `.mtl` map directive.
fn parse_mtl_map_args(rest: &str) -> (String, Option<f32>) {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    let mut i = 0usize;
    let mut bump_mult: Option<f32> = None;
    while i < toks.len() {
        match toks[i] {
            "-bm" => {
                if let Some(v) = toks.get(i + 1).and_then(|s| s.parse::<f32>().ok()) {
                    bump_mult = Some(v.clamp(0.0, 4.0));
                }
                i += 2;
            }
            "-blendu" | "-blendv" | "-clamp" | "-imfchan" | "-texres" => {
                i += 2;
            }
            "-mm" => {
                i += 3;
            }
            "-o" | "-s" | "-t" => {
                i += 1;
                let mut skipped = 0;
                while i < toks.len() && skipped < 3 && toks[i].parse::<f32>().is_ok() {
                    i += 1;
                    skipped += 1;
                }
            }
            _ => {
                return (toks[i..].join(" "), bump_mult);
            }
        }
    }
    (String::new(), bump_mult)
}

fn load_mtl_texture(
    tex_rel: &str,
    mtl_sub_dir: &str,
    opts: &AssetImportOptions,
) -> Option<TextureBinding> {
    if tex_rel.is_empty() {
        return None;
    }
    let rel_from_obj = if mtl_sub_dir.is_empty() {
        tex_rel.to_string()
    } else {
        format!("{mtl_sub_dir}/{}", tex_rel.trim_start_matches("./"))
    };
    let bytes = opts.read_sidecar_bytes(&rel_from_obj).ok()?;
    let tex = TextureImage::from_image_bytes_resized(&bytes, opts.max_texture_dim).ok()?;
    Some(TextureBinding::from_image(tex))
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
        let rest = line[tag.len()..].trim();
        match tag {
            "newmtl" => {
                let nm = rest.to_string();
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
                            m.kd_linear[0] = srgb_f32_to_linear(nums[0].clamp(0.0, 1.0));
                            m.kd_linear[1] = srgb_f32_to_linear(nums[1].clamp(0.0, 1.0));
                            m.kd_linear[2] = srgb_f32_to_linear(nums[2].clamp(0.0, 1.0));
                        }
                    }
                }
            }
            "Ke" => {
                if let Some(ref nm) = cur_name {
                    let nums: Vec<f32> = parts.filter_map(|t| t.parse::<f32>().ok()).collect();
                    if nums.len() >= 3 {
                        if let Some(m) = out.get_mut(nm) {
                            m.ke_linear = [
                                srgb_f32_to_linear(nums[0].clamp(0.0, 1.0)),
                                srgb_f32_to_linear(nums[1].clamp(0.0, 1.0)),
                                srgb_f32_to_linear(nums[2].clamp(0.0, 1.0)),
                            ];
                        }
                    }
                }
            }
            "Ns" => {
                // Convert Phong shininess (0..1000) to PBR roughness (0.04..1.0)
                if let Some(ref nm) = cur_name {
                    if let Some(ns) = parts.next().and_then(|t| t.parse::<f32>().ok()) {
                        if let Some(m) = out.get_mut(nm) {
                            let r = (2.0 / (ns.max(0.0) + 2.0)).powf(0.25).clamp(0.04, 1.0);
                            m.roughness = r;
                        }
                    }
                }
            }
            "Pr" => {
                if let Some(ref nm) = cur_name {
                    if let Some(pr) = parts.next().and_then(|t| t.parse::<f32>().ok()) {
                        if let Some(m) = out.get_mut(nm) {
                            m.roughness = pr.clamp(0.04, 1.0);
                        }
                    }
                }
            }
            "Pm" => {
                if let Some(ref nm) = cur_name {
                    if let Some(pm) = parts.next().and_then(|t| t.parse::<f32>().ok()) {
                        if let Some(m) = out.get_mut(nm) {
                            m.metallic = pm.clamp(0.0, 1.0);
                        }
                    }
                }
            }
            "Ks" => {
                // Subtle metallic hint only if Pm was not set and Ks is strongly chromatic/high
                if let Some(ref nm) = cur_name {
                    let nums: Vec<f32> = parts.filter_map(|t| t.parse::<f32>().ok()).collect();
                    if nums.len() >= 3 {
                        if let Some(m) = out.get_mut(nm) {
                            let max_ks = nums[0].max(nums[1]).max(nums[2]);
                            if m.metallic <= 0.01 && max_ks > 0.65 {
                                m.metallic = ((max_ks - 0.5) * 1.6).clamp(0.0, 0.85);
                            }
                        }
                    }
                }
            }
            "d" => {
                if let Some(ref nm) = cur_name {
                    if let Some(a) = parts.next().and_then(|t| t.parse::<f32>().ok()) {
                        if let Some(m) = out.get_mut(nm) {
                            m.kd_linear[3] = a.clamp(0.0, 1.0);
                        }
                    }
                }
            }
            "Tr" => {
                if let Some(ref nm) = cur_name {
                    if let Some(tr) = parts.next().and_then(|t| t.parse::<f32>().ok()) {
                        if let Some(m) = out.get_mut(nm) {
                            m.kd_linear[3] = (1.0 - tr).clamp(0.0, 1.0);
                        }
                    }
                }
            }
            "map_Kd" => {
                if let Some(nm) = cur_name.as_ref() {
                    let (tex_rel, _) = parse_mtl_map_args(rest);
                    if let Some(binding) = load_mtl_texture(&tex_rel, mtl_sub_dir, opts) {
                        if let Some(m) = out.get_mut(nm) {
                            m.texture = Some(binding);
                        }
                    }
                }
            }
            "map_Bump" | "bump" | "norm" => {
                if let Some(nm) = cur_name.as_ref() {
                    let (tex_rel, bm) = parse_mtl_map_args(rest);
                    if let Some(binding) = load_mtl_texture(&tex_rel, mtl_sub_dir, opts) {
                        if let Some(m) = out.get_mut(nm) {
                            m.normal_texture = Some(binding);
                            if let Some(scale) = bm {
                                m.normal_scale = scale;
                            }
                        }
                    }
                }
            }
            "map_Ke" => {
                if let Some(nm) = cur_name.as_ref() {
                    let (tex_rel, _) = parse_mtl_map_args(rest);
                    if let Some(binding) = load_mtl_texture(&tex_rel, mtl_sub_dir, opts) {
                        if let Some(m) = out.get_mut(nm) {
                            m.emissive_texture = Some(binding);
                        }
                    }
                }
            }
            "map_d" => {
                if let Some(nm) = cur_name.as_ref() {
                    let (tex_rel, _) = parse_mtl_map_args(rest);
                    if let Some(binding) = load_mtl_texture(&tex_rel, mtl_sub_dir, opts) {
                        if let Some(m) = out.get_mut(nm) {
                            m.alpha_texture = Some(binding);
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
    encode_mesh_buffers_to_obj(&mesh)
}

/// Export an `ExportedMeshBuffers` directly as Wavefront `.obj` bytes (used for both splat micro-meshes
/// and watertight Surface Nets reconstructions).
pub fn encode_mesh_buffers_to_obj(mesh: &ExportedMeshBuffers) -> Vec<u8> {
    let mut s = String::with_capacity(mesh.positions.len() * 48 + mesh.indices.len() * 12);
    s.push_str("# Exported by SplaX Engine\no SplaXExport\n");
    for (p, c) in mesh.positions.iter().zip(mesh.colors_rgba.iter()) {
        let r = linear_to_srgb_u8(c[0]) as f32 / 255.0;
        let g = linear_to_srgb_u8(c[1]) as f32 / 255.0;
        let b = linear_to_srgb_u8(c[2]) as f32 / 255.0;
        let _ = writeln!(
            s,
            "v {:.5} {:.5} {:.5} {:.4} {:.4} {:.4}",
            p[0], p[1], p[2], r, g, b
        );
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
