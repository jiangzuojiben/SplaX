//! Pure-Rust glTF 2.0 / GLB bidirectional codec with Khronos `KHR_gaussian_splatting`,
//! `KHR_gaussian_splatting_compression_spz`, and standard PBR `TRIANGLES` mesh support.

use crate::codecs::mesh_to_splats::{
    AlphaMode, ExportedMeshBuffers, MeshPrimitive, MrMaterialSlotResolver, TextureBinding,
    TextureImage, TextureWrap, UvTransform, bake_mesh_primitives_with_materials, linear_to_srgb_u8,
    spec_gloss_to_mr, splats_to_export_mesh, srgb_u8_to_linear,
};
use crate::codecs::spz_codec::{decode_spz, encode_spz};
use crate::codecs::{
    AssetExportOptions, AssetImportOptions, CoordSystem, GltfExportMode, MAX_IMPORT_SPLATS,
    splat_from_gaussian, splat_to_gaussian,
};
use base64::Engine as _;
use engine_splat::types::{
    FootprintShape, ImportedAnimClip, ImportedAnimInterp, ImportedBone, ImportedBoneTrack,
    ImportedSkeleton, MaterialGpu, SplatGpu, SplatShData, WorldBuffer,
};
use glam::{Mat4, Quat, Vec2, Vec3};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

const GLB_MAGIC: u32 = 0x4654_6C67; // "glTF"
const GLB_VERSION_2: u32 = 2;
const CHUNK_JSON: u32 = 0x4E4F_534A; // "JSON"
const CHUNK_BIN: u32 = 0x004E_4942; // "BIN\0"
const SH_C0: f32 = 0.28209479177387814;
/// Upper bound on input glTF triangle-mesh accessor elements (candles pack alone has 8.17M verts).
const MAX_MESH_ACCESSOR_ELEMENTS: usize = 20_000_000;

/// Decode a binary `.glb` (glTF 2.0) buffer into a `WorldBuffer`.
/// Automatically detects `KHR_gaussian_splatting` / `KHR_gaussian_splatting_compression_spz`
/// primitives OR samples standard `TRIANGLES` meshes (with node transforms & PNG textures).
pub fn decode_glb(
    name: impl Into<String>,
    bytes: &[u8],
    opts: &AssetImportOptions,
) -> Result<WorldBuffer, String> {
    if bytes.len() < 20 {
        return Err("GLB file too small (< 20 bytes)".to_string());
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    if magic != GLB_MAGIC {
        return Err(format!("Invalid GLB magic 0x{magic:08X} (expected 'glTF')"));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != GLB_VERSION_2 {
        return Err(format!("Unsupported glTF version {version} (expected 2)"));
    }
    let total_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    if total_len > bytes.len() || total_len < 20 {
        return Err(format!(
            "GLB header length {total_len} invalid for buffer of {} bytes",
            bytes.len()
        ));
    }

    let mut cur = 12usize;
    let mut json_slice: Option<&[u8]> = None;
    let mut bin_slice: Option<&[u8]> = None;

    while cur + 8 <= total_len {
        let chunk_len = u32::from_le_bytes(bytes[cur..cur + 4].try_into().unwrap()) as usize;
        let chunk_type = u32::from_le_bytes(bytes[cur + 4..cur + 8].try_into().unwrap());
        cur += 8;
        if cur.checked_add(chunk_len).map(|e| e > total_len).unwrap_or(true) {
            return Err("GLB chunk extends past end of file".to_string());
        }
        let data = &bytes[cur..cur + chunk_len];
        match chunk_type {
            CHUNK_JSON if json_slice.is_none() => json_slice = Some(data),
            CHUNK_BIN if bin_slice.is_none() => bin_slice = Some(data),
            _ => {}
        }
        cur += chunk_len;
    }

    let json_bytes = json_slice.ok_or("GLB missing JSON chunk")?;
    let root: Value = serde_json::from_slice(json_bytes)
        .map_err(|e| format!("Invalid GLB JSON chunk: {e}"))?;
    decode_gltf_document(name, &root, bin_slice, opts)
}

/// Decode a JSON `.gltf` buffer (supporting data-URI base64 buffers and relative external `.bin` files).
pub fn decode_gltf(
    name: impl Into<String>,
    bytes: &[u8],
    opts: &AssetImportOptions,
) -> Result<WorldBuffer, String> {
    let root: Value =
        serde_json::from_slice(bytes).map_err(|e| format!("Invalid .gltf JSON: {e}"))?;
    decode_gltf_document(name, &root, None, opts)
}

fn resolve_gltf_buffers(
    root: &Value,
    glb_bin: Option<&[u8]>,
    opts: &AssetImportOptions,
) -> Result<Vec<Vec<u8>>, String> {
    let Some(arr) = root.get("buffers").and_then(|v| v.as_array()) else {
        return Ok(glb_bin.map(|b| vec![b.to_vec()]).unwrap_or_default());
    };
    let mut out = Vec::with_capacity(arr.len());
    for (idx, buf) in arr.iter().enumerate() {
        if let Some(uri) = buf.get("uri").and_then(|u| u.as_str()) {
            if let Some(b64_part) = uri.split_once(";base64,").map(|(_, d)| d) {
                let decoded = base64::engine::general_purpose::STANDARD
                    .decode(b64_part.trim())
                    .map_err(|e| format!("Invalid base64 glTF buffer[{idx}]: {e}"))?;
                out.push(decoded);
            } else {
                let data = opts.read_sidecar_bytes(uri).map_err(|e| {
                    format!("Failed to resolve external glTF buffer URI '{uri}': {e}")
                })?;
                out.push(data);
            }
        } else if idx == 0 {
            if let Some(b) = glb_bin {
                out.push(b.to_vec());
            } else {
                return Err("glTF buffer[0] omits uri without GLB BIN chunk".to_string());
            }
        } else {
            return Err(format!("glTF buffer[{idx}] missing uri"));
        }
    }
    Ok(out)
}

fn decode_gltf_document(
    name: impl Into<String>,
    root: &Value,
    glb_bin: Option<&[u8]>,
    opts: &AssetImportOptions,
) -> Result<WorldBuffer, String> {
    let name_str = name.into();
    let buffers = resolve_gltf_buffers(root, glb_bin, opts)?;
    let buffer_views = root
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let accessors = root
        .get("accessors")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let meshes = root
        .get("meshes")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let materials = root
        .get("materials")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let nodes = root
        .get("nodes")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    // Pre-decode ONLY raster textures referenced by materials (downscaled to `opts.max_texture_dim`)
    let textures = load_gltf_textures(root, &buffers, &buffer_views, opts);
    let footprint = if opts.stylize_pixel {
        FootprintShape::HardDisc
    } else {
        FootprintShape::SoftGaussian
    };
    let mut mat_table = GltfMaterialTable::new(footprint, opts.material_outline_groups);

    // Traverse scene graph to collect `(mesh_index, world_transform)` pairs
    let mut mesh_instances: Vec<(usize, Mat4)> = Vec::new();
    if !nodes.is_empty() {
        let root_indices: Vec<usize> = if let Some(scenes) = root.get("scenes").and_then(|v| v.as_array()) {
            let scene_idx = root.get("scene").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            scenes
                .get(scene_idx)
                .and_then(|sc| sc.get("nodes"))
                .and_then(|n| n.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().map(|u| u as usize))
                        .collect()
                })
                .unwrap_or_else(|| (0..nodes.len()).collect())
        } else {
            (0..nodes.len()).collect()
        };

        let mut visits = 0u32;
        for ridx in root_indices {
            traverse_gltf_node(&nodes, ridx, Mat4::IDENTITY, 0, &mut visits, &mut mesh_instances);
        }
    }
    if mesh_instances.is_empty() {
        for m_idx in 0..meshes.len() {
            mesh_instances.push((m_idx, Mat4::IDENTITY));
        }
    }

    let mut direct_splats: Vec<SplatGpu> = Vec::new();
    let mut direct_sh_f32: Vec<f32> = Vec::new();
    let mut direct_sh_degree: u8 = 0;
    let mut mesh_primitives: Vec<MeshPrimitive> = Vec::new();

    for (mesh_idx, world_m) in mesh_instances {
        let Some(mesh) = meshes.get(mesh_idx) else {
            continue;
        };
        let Some(prims) = mesh.get("primitives").and_then(|v| v.as_array()) else {
            continue;
        };
        for prim in prims {
            // 1. Check `KHR_gaussian_splatting_compression_spz` extension first!
            if let Some(spz_ext) = prim
                .get("extensions")
                .and_then(|e| e.get("KHR_gaussian_splatting_compression_spz"))
                .or_else(|| {
                    prim.get("extensions")
                        .and_then(|e| e.get("KHR_gaussian_splatting"))
                        .and_then(|g| g.get("extensions"))
                        .and_then(|e| e.get("KHR_gaussian_splatting_compression_spz"))
                })
            {
                if let Some(bv_idx) = spz_ext.get("bufferView").and_then(|v| v.as_u64()) {
                    let slice = get_buffer_view_slice(&buffers, &buffer_views, bv_idx as usize)?;
                    let wb = decode_spz(&name_str, slice, CoordSystem::SplaxYUp)?;
                    if direct_splats.len().saturating_add(wb.splats.len()) > MAX_IMPORT_SPLATS {
                        return Err(format!(
                            "glTF total Gaussian splat count exceeds safety cap {MAX_IMPORT_SPLATS}"
                        ));
                    }
                    if direct_splats.is_empty() && wb.sh.degree > 0 && wb.sh.splat_count() == wb.splats.len() {
                        direct_sh_degree = wb.sh.degree;
                        direct_sh_f32.reserve(wb.sh.coeffs_u8.len());
                        for &b in &wb.sh.coeffs_u8 {
                            direct_sh_f32.push(SplatShData::dequantize_coeff(b, wb.sh.scale));
                        }
                    }
                    for s in wb.splats {
                        direct_splats.push(s.transformed(world_m));
                    }
                    continue;
                }
            }

            // 2. Check `KHR_gaussian_splatting` point primitive (formal or draft attribute names)
            let attrs = prim.get("attributes").and_then(|v| v.as_object());
            let has_gs_ext = prim
                .get("extensions")
                .and_then(|e| e.get("KHR_gaussian_splatting"))
                .is_some();
            let has_gs_attrs = attrs
                .map(|a| {
                    a.contains_key("KHR_gaussian_splatting:SCALE")
                        || a.contains_key("_SCALE")
                        || a.contains_key("KHR_gaussian_splatting:ROTATION")
                        || a.contains_key("_ROTATION")
                })
                .unwrap_or(false);

            if has_gs_ext || has_gs_attrs {
                let (parsed, prim_sh_deg, prim_sh_vals) = decode_gltf_gaussian_primitive(
                    prim,
                    &buffers,
                    &buffer_views,
                    &accessors,
                    world_m,
                )?;
                if direct_splats.len().saturating_add(parsed.len()) > MAX_IMPORT_SPLATS {
                    return Err(format!(
                        "glTF total Gaussian splat count exceeds safety cap {MAX_IMPORT_SPLATS}"
                    ));
                }
                if prim_sh_deg > 0 {
                    if direct_splats.is_empty() {
                        direct_sh_degree = prim_sh_deg;
                        direct_sh_f32.extend(prim_sh_vals);
                    } else if direct_sh_degree == prim_sh_deg {
                        direct_sh_f32.extend(prim_sh_vals);
                    }
                } else if direct_sh_degree > 0 {
                    let k3 = SplatShData::coeffs_per_splat(direct_sh_degree) * 3;
                    direct_sh_f32.resize(direct_sh_f32.len() + parsed.len() * k3, 0.0);
                }
                direct_splats.extend(parsed);
                continue;
            }

            // 3. TRIANGLES (4), TRIANGLE_STRIP (5), TRIANGLE_FAN (6), LINES (1/2/3), POINTS (0)
            let mode = prim.get("mode").and_then(|v| v.as_u64()).unwrap_or(4);
            if matches!(mode, 1 | 2 | 3 | 4 | 5 | 6) {
                if let Some(mut mp) = decode_gltf_triangle_primitive(
                    prim,
                    mode,
                    &buffers,
                    &buffer_views,
                    &accessors,
                    &materials,
                    &textures,
                    &mut mat_table,
                    world_m,
                )? {
                    if mp.alpha_mode == AlphaMode::Blend {
                        if let Some(cutoff) = opts.blend_cutoff.filter(|v| (0.01..=0.99).contains(v)) {
                            // Skip uniformly rejected layers before distributing the sample budget.
                            if mp.colors.is_empty() && mp.base_color[3] < cutoff {
                                continue;
                            }
                            mp.alpha_mode = AlphaMode::Mask;
                            mp.alpha_cutoff = cutoff;
                        }
                    }
                    mesh_primitives.push(mp);
                }
            } else if mode == 0 {
                // Plain POINTS fallback (no KHR_gaussian_splatting): import as small colored splats
                let (parsed, _, _) = decode_gltf_gaussian_primitive(
                    prim,
                    &buffers,
                    &buffer_views,
                    &accessors,
                    world_m,
                )?;
                if direct_splats.len().saturating_add(parsed.len()) > MAX_IMPORT_SPLATS {
                    return Err(format!(
                        "glTF total Gaussian splat count exceeds safety cap {MAX_IMPORT_SPLATS}"
                    ));
                }
                direct_splats.extend(parsed);
            }
        }
    }

    let mut skin_weights: Vec<([u16; 4], [f32; 4])> = Vec::new();
    let mut pbr_packed: Vec<u32> = Vec::new();
    let mut gstex_data = engine_splat::types::SplatGstexData::default();
    let mut oct12_normals = false;
    let mut bake_warnings: Vec<String> = Vec::new();
    if !mesh_primitives.is_empty() {
        let sampled = bake_mesh_primitives_with_materials(
            &name_str,
            &mesh_primitives,
            opts,
            Some(&mut mat_table),
        )?;
        bake_warnings.extend(sampled.import_warnings);
        let pre_len = direct_splats.len();
        if !sampled.skin_weights.is_empty() {
            if pre_len > 0 {
                skin_weights.resize(pre_len, ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0]));
            }
            skin_weights.extend(sampled.skin_weights);
        }
        if !sampled.pbr.is_empty() {
            if pre_len > 0 {
                pbr_packed.resize(pre_len, 0);
            }
            pbr_packed.extend(sampled.pbr.packed_u32);
        }
        if !sampled.gstex.is_empty() {
            let mut uvs = if pre_len > 0 {
                vec![engine_splat::types::SplatGstexUvGpu::default(); pre_len]
            } else {
                Vec::new()
            };
            uvs.extend(sampled.gstex.uvs);
            gstex_data = engine_splat::types::SplatGstexData {
                atlas_dim: sampled.gstex.atlas_dim,
                layers: sampled.gstex.layers,
                uvs,
            };
        }
        if pre_len == 0 {
            oct12_normals = sampled.oct12_normals;
        }
        direct_splats.extend(sampled.splats);
    }

    if direct_splats.is_empty() {
        return Err("glTF/GLB contained no importable Gaussian splats or triangle meshes".to_string());
    }
    let mut wb = WorldBuffer::from_splats(name_str, direct_splats);
    if direct_sh_degree > 0
        && direct_sh_f32.len() == wb.splats.len() * SplatShData::coeffs_per_splat(direct_sh_degree) * 3
    {
        let max_abs = direct_sh_f32.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
        wb.sh = SplatShData {
            degree: direct_sh_degree,
            scale: max_abs,
            coeffs_u8: direct_sh_f32
                .iter()
                .map(|&v| SplatShData::quantize_coeff(v, max_abs))
                .collect(),
        };
    }
    if mat_table.has_explicit_materials {
        wb.materials = mat_table.materials;
    }
    wb.import_warnings.extend(bake_warnings);
    if mat_table.merged_overflow_count > 0 {
        wb.import_warnings.push(format!(
            "glTF material table reached 2047-slot GPU limit; merged {} extra material variants to nearest PBR match",
            mat_table.merged_overflow_count
        ));
    }
    wb.skin_weights = skin_weights;
    wb.oct12_normals = oct12_normals;
    if pbr_packed.len() == wb.splats.len() && !pbr_packed.is_empty() {
        wb.pbr = engine_splat::types::SplatPbrData {
            packed_u32: pbr_packed,
        };
    }
    if !gstex_data.is_empty() && gstex_data.uvs.len() == wb.splats.len() {
        wb.gstex = gstex_data;
    }

    // 4. Parse glTF 2.0 `skins[]` and `animations[]` into `wb.skeleton` + `wb.animations`!
    let (skeleton, node_to_bone) = parse_gltf_primary_skin(root, &nodes, &buffers, &buffer_views, &accessors);
    if let Some(skel) = skeleton {
        let clips = parse_gltf_animations(root, &node_to_bone, &buffers, &buffer_views, &accessors);
        wb.skeleton = Some(skel);
        wb.animations = clips;
    }
    Ok(wb)
}

fn traverse_gltf_node(
    nodes: &[Value],
    idx: usize,
    parent_m: Mat4,
    depth: u32,
    visits: &mut u32,
    out: &mut Vec<(usize, Mat4)>,
) {
    if depth > 64 || *visits >= 65_536 {
        return;
    }
    *visits += 1;
    let Some(node) = nodes.get(idx) else {
        return;
    };
    let local = parse_gltf_node_matrix(node);
    let world = parent_m * local;
    if let Some(m_idx) = node.get("mesh").and_then(|v| v.as_u64()) {
        out.push((m_idx as usize, world));
    }
    if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
        for ch in children {
            if let Some(ci) = ch.as_u64() {
                traverse_gltf_node(nodes, ci as usize, world, depth + 1, visits, out);
            }
        }
    }
}

fn parse_gltf_node_matrix(node: &Value) -> Mat4 {
    if let Some(arr) = node.get("matrix").and_then(|v| v.as_array()) {
        if arr.len() == 16 {
            let mut m = [0.0f32; 16];
            for (i, v) in arr.iter().enumerate() {
                m[i] = v.as_f64().unwrap_or(0.0) as f32;
            }
            let mat = Mat4::from_cols_array(&m);
            if mat.is_finite() {
                return mat;
            }
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
            )
        })
        .unwrap_or(Vec3::ZERO);
    let r = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| {
            crate::codecs::safe_normalize_quat(Quat::from_xyzw(
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
                a[3].as_f64().unwrap_or(1.0) as f32,
            ))
        })
        .unwrap_or(Quat::IDENTITY);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(1.0) as f32,
                a[1].as_f64().unwrap_or(1.0) as f32,
                a[2].as_f64().unwrap_or(1.0) as f32,
            )
        })
        .unwrap_or(Vec3::ONE);
    Mat4::from_scale_rotation_translation(s, r, t)
}

#[derive(Clone)]
struct LoadedGltfTexture {
    image: Arc<TextureImage>,
    wrap_s: TextureWrap,
    wrap_t: TextureWrap,
}

fn spec_gloss_factors(sg: &Value) -> ([f32; 3], f32) {
    let specular = sg
        .get("specularFactor")
        .and_then(Value::as_array)
        .filter(|a| a.len() >= 3)
        .map(|a| std::array::from_fn(|i| (a[i].as_f64().unwrap_or(1.0) as f32).clamp(0.0, 1.0)))
        .unwrap_or([1.0; 3]);
    let glossiness = sg
        .get("glossinessFactor")
        .and_then(Value::as_f64)
        .unwrap_or(1.0) as f32;
    (specular, glossiness.clamp(0.0, 1.0))
}

struct GltfMaterialTable {
    materials: Vec<MaterialGpu>,
    /// glTF material index -> (base_slot, optional_emissive_slot)
    index_map: HashMap<usize, (u16, Option<u16>)>,
    /// Lazy `(mat_idx, metallic_bin, roughness_bin) -> slot` cache for `metallicRoughnessTexture`.
    mr_cache: HashMap<(usize, u8, u8), u16>,
    has_explicit_materials: bool,
    footprint: FootprintShape,
    material_outline_groups: bool,
    merged_overflow_count: usize,
}

impl GltfMaterialTable {
    fn new(footprint: FootprintShape, material_outline_groups: bool) -> Self {
        let default_mat = MaterialGpu::from_params(
            [255, 255, 255],
            1.0,
            0.0,
            0.72,
            0.5,
            1.0,
            [0.0, 0.0, 0.0],
            0.0,
            1, // DefaultLit
            0.0,
            0.1,
            [255, 180, 140],
            0.5,
            footprint,
            0,
            1,
            0,
            false,
            false,
            false,
        );
        Self {
            materials: vec![default_mat],
            index_map: HashMap::new(),
            mr_cache: HashMap::new(),
            has_explicit_materials: false,
            footprint,
            material_outline_groups,
            merged_overflow_count: 0,
        }
    }

    /// Find the closest existing material slot by `(metallic, roughness, shading_model, emissive)`
    /// when the 11-bit GPU material table (2047 slots) is full.
    fn find_nearest_slot(&self, target: &MaterialGpu) -> u16 {
        let target_sm = (target.packed_ext[0] >> 24) & 0xF;
        let mut best_slot = 0u16;
        let mut best_dist = f32::INFINITY;
        for (i, m) in self.materials.iter().enumerate() {
            let dm = m.pbr_params[0] - target.pbr_params[0];
            let dr = m.pbr_params[1] - target.pbr_params[1];
            let de0 = m.emissive_sss[0] - target.emissive_sss[0];
            let de1 = m.emissive_sss[1] - target.emissive_sss[1];
            let de2 = m.emissive_sss[2] - target.emissive_sss[2];
            let sm_pen = if ((m.packed_ext[0] >> 24) & 0xF) != target_sm {
                2.0
            } else {
                0.0
            };
            let dist = dm * dm + dr * dr + 0.5 * (de0 * de0 + de1 * de1 + de2 * de2) + sm_pen;
            if dist < best_dist {
                best_dist = dist;
                best_slot = i as u16;
            }
        }
        best_slot
    }

    fn resolve_or_insert(
        &mut self,
        mat_idx: usize,
        mat: &Value,
        has_emissive_texture: bool,
    ) -> (u16, Option<u16>) {
        if let Some(&slots) = self.index_map.get(&mat_idx) {
            return slots;
        }
        let pbr = mat.get("pbrMetallicRoughness");
        let sg_ext = mat
            .get("extensions")
            .and_then(|e| e.get("KHR_materials_pbrSpecularGlossiness"));
        let trans_ext = mat
            .get("extensions")
            .and_then(|e| e.get("KHR_materials_transmission"));
        let cc_ext = mat
            .get("extensions")
            .and_then(|e| e.get("KHR_materials_clearcoat"));

        let (mut metallic, mut roughness, mut spec_val) = if let Some(pbr) = pbr {
            let has_mr_tex = pbr.get("metallicRoughnessTexture").is_some();
            let m = pbr
                .get("metallicFactor")
                .and_then(|v| v.as_f64())
                .map(|v| (v as f32).clamp(0.0, 1.0))
                .unwrap_or(if has_mr_tex { 1.0 } else { 0.0 });
            let r = pbr
                .get("roughnessFactor")
                .and_then(|v| v.as_f64())
                .map(|v| (v as f32).clamp(0.04, 1.0))
                .unwrap_or(if has_mr_tex { 1.0 } else { 0.72 });
            (m, r, 0.5f32)
        } else if let Some(sg) = sg_ext {
            let (specular, glossiness) = spec_gloss_factors(sg);
            let (m, r) = spec_gloss_to_mr(specular, glossiness, [1.0; 4]);
            (m, r, 0.5f32)
        } else {
            (0.0f32, 0.72f32, 0.5f32)
        };

        let transmission = trans_ext
            .and_then(|t| t.get("transmissionFactor"))
            .and_then(|v| v.as_f64())
            .map(|v| (v as f32).clamp(0.0, 1.0))
            .unwrap_or(0.0);
        let mut clear_coat = cc_ext
            .and_then(|c| c.get("clearcoatFactor"))
            .and_then(|v| v.as_f64())
            .map(|v| (v as f32).clamp(0.0, 1.0))
            .unwrap_or(0.0);
        let mut clear_coat_roughness = cc_ext
            .and_then(|c| c.get("clearcoatRoughnessFactor"))
            .and_then(|v| v.as_f64())
            .map(|v| (v as f32).clamp(0.04, 1.0))
            .unwrap_or(0.12);

        if transmission > 0.1 {
            metallic = 0.0;
            roughness = roughness.min(0.12);
            spec_val = 0.9;
            clear_coat = clear_coat.max(0.85);
            clear_coat_roughness = clear_coat_roughness.min(0.06);
        }

        let emissive_factor = mat
            .get("emissiveFactor")
            .and_then(|v| v.as_array())
            .filter(|a| a.len() == 3)
            .map(|a| {
                [
                    (a[0].as_f64().unwrap_or(0.0) as f32).max(0.0),
                    (a[1].as_f64().unwrap_or(0.0) as f32).max(0.0),
                    (a[2].as_f64().unwrap_or(0.0) as f32).max(0.0),
                ]
            })
            .unwrap_or([0.0, 0.0, 0.0]);
        let emissive_strength = mat
            .get("extensions")
            .and_then(|e| e.get("KHR_materials_emissive_strength"))
            .and_then(|e| e.get("emissiveStrength"))
            .and_then(|v| v.as_f64())
            .map(|v| (v as f32).max(0.0))
            .unwrap_or(1.0);

        let is_unlit = mat
            .get("extensions")
            .and_then(|e| e.get("KHR_materials_unlit"))
            .is_some();
        let double_sided = mat
            .get("doubleSided")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let alpha_mode = mat
            .get("alphaMode")
            .and_then(|v| v.as_str())
            .unwrap_or("OPAQUE");
        let shading_model: u8 = if is_unlit {
            0 // Unlit
        } else if double_sided && alpha_mode == "MASK" {
            3 // TwoSidedFoliage
        } else if clear_coat > 0.01 {
            2 // ClearCoat
        } else {
            1 // DefaultLit
        };

        let outline_group_id = if self.material_outline_groups {
            ((mat_idx % 254) + 1) as u16
        } else {
            1
        };

        let em_peak = emissive_factor[0].max(emissive_factor[1]).max(emissive_factor[2]);
        let base_emissive = if has_emissive_texture {
            ([0.0, 0.0, 0.0], 0.0)
        } else if em_peak > 1e-4 {
            (emissive_factor, emissive_strength)
        } else {
            ([0.0, 0.0, 0.0], 0.0)
        };

        let candidate_base = MaterialGpu::from_params(
            [255, 255, 255],
            1.0,
            metallic,
            roughness,
            spec_val,
            1.0,
            base_emissive.0,
            base_emissive.1,
            shading_model,
            clear_coat,
            clear_coat_roughness,
            [255, 180, 140],
            0.5,
            self.footprint,
            0,
            outline_group_id,
            0,
            false,
            false,
            false,
        );
        // Cap at 11-bit local_mat_slot max (2047) with nearest-neighbor fallback instead of silent slot 0.
        let base_slot = if self.materials.len() >= 2047 {
            self.merged_overflow_count += 1;
            self.find_nearest_slot(&candidate_base)
        } else {
            let s = self.materials.len() as u16;
            self.materials.push(candidate_base);
            s
        };
        self.has_explicit_materials = true;

        let em_slot = if has_emissive_texture {
            let em_rgb = if em_peak > 1e-4 {
                emissive_factor
            } else {
                [1.0, 1.0, 1.0]
            };
            let candidate_em = MaterialGpu::from_params(
                [255, 255, 255],
                1.0,
                metallic,
                roughness,
                spec_val,
                1.0,
                em_rgb,
                emissive_strength.max(1.0),
                shading_model,
                clear_coat,
                clear_coat_roughness,
                [255, 180, 140],
                0.5,
                self.footprint,
                0,
                outline_group_id,
                0,
                false,
                false,
                false,
            );
            if self.materials.len() < 2047 {
                let slot = self.materials.len() as u16;
                self.materials.push(candidate_em);
                Some(slot)
            } else {
                self.merged_overflow_count += 1;
                Some(self.find_nearest_slot(&candidate_em))
            }
        } else {
            None
        };

        self.index_map.insert(mat_idx, (base_slot, em_slot));
        (base_slot, em_slot)
    }
}

impl MrMaterialSlotResolver for GltfMaterialTable {
    fn resolve_mr_slot(&mut self, gltf_mat_idx: usize, metallic_bin: u8, roughness_bin: u8) -> u16 {
        let key = (gltf_mat_idx, metallic_bin.min(3), roughness_bin.min(3));
        if let Some(&slot) = self.mr_cache.get(&key) {
            return slot;
        }
        let Some(&(base_slot, _)) = self.index_map.get(&gltf_mat_idx) else {
            return 0;
        };
        const METAL_BINS: [f32; 4] = [0.0, 0.33, 0.67, 0.98];
        const ROUGH_BINS: [f32; 4] = [0.08, 0.35, 0.65, 0.92];
        let mut mat = self.materials[base_slot as usize];
        mat.pbr_params[0] = METAL_BINS[key.1 as usize];
        mat.pbr_params[1] = ROUGH_BINS[key.2 as usize];
        let slot = if self.materials.len() >= 2047 {
            self.merged_overflow_count += 1;
            self.find_nearest_slot(&mat)
        } else {
            let s = self.materials.len() as u16;
            self.materials.push(mat);
            s
        };
        self.mr_cache.insert(key, slot);
        slot
    }
}

fn collect_referenced_texture_indices(root: &Value) -> HashSet<usize> {
    let mut referenced = HashSet::new();
    let Some(mats) = root.get("materials").and_then(|v| v.as_array()) else {
        return referenced;
    };
    let mut mark_tex = |obj: Option<&Value>| {
        if let Some(idx) = obj.and_then(|t| t.get("index")).and_then(|v| v.as_u64()) {
            referenced.insert(idx as usize);
        }
    };
    for mat in mats {
        if let Some(pbr) = mat.get("pbrMetallicRoughness") {
            mark_tex(pbr.get("baseColorTexture"));
            mark_tex(pbr.get("metallicRoughnessTexture"));
        }
        if let Some(exts) = mat.get("extensions") {
            if let Some(sg) = exts.get("KHR_materials_pbrSpecularGlossiness") {
                mark_tex(sg.get("diffuseTexture"));
                mark_tex(sg.get("specularGlossinessTexture"));
            }
            if let Some(cc) = exts.get("KHR_materials_clearcoat") {
                mark_tex(cc.get("clearcoatTexture"));
            }
            if let Some(tr) = exts.get("KHR_materials_transmission") {
                mark_tex(tr.get("transmissionTexture"));
            }
        }
        mark_tex(mat.get("normalTexture"));
        mark_tex(mat.get("occlusionTexture"));
        mark_tex(mat.get("emissiveTexture"));
    }
    referenced
}

fn load_gltf_textures(
    root: &Value,
    buffers: &[Vec<u8>],
    buffer_views: &[Value],
    opts: &AssetImportOptions,
) -> Vec<Option<LoadedGltfTexture>> {
    let Some(images_val) = root.get("images").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let tex_arr = root.get("textures").and_then(|v| v.as_array());
    let samplers_arr = root.get("samplers").and_then(|v| v.as_array());
    let max_dim = opts.sanitized().max_texture_dim;

    let ref_tex = collect_referenced_texture_indices(root);
    let mut ref_images: HashSet<usize> = HashSet::new();
    let insert_tex_sources = |tex: &Value, dst: &mut HashSet<usize>| {
        if let Some(img_idx) = tex.get("source").and_then(|v| v.as_u64()) {
            dst.insert(img_idx as usize);
        }
        if let Some(dds_idx) = tex
            .get("extensions")
            .and_then(|e| e.get("MSFT_texture_dds"))
            .and_then(|d| d.get("source"))
            .and_then(|v| v.as_u64())
        {
            dst.insert(dds_idx as usize);
        }
        if let Some(webp_idx) = tex
            .get("extensions")
            .and_then(|e| e.get("EXT_texture_webp"))
            .and_then(|d| d.get("source"))
            .and_then(|v| v.as_u64())
        {
            dst.insert(webp_idx as usize);
        }
    };
    if let Some(t_arr) = tex_arr {
        if ref_tex.is_empty() {
            for tex in t_arr {
                insert_tex_sources(tex, &mut ref_images);
            }
        } else {
            for tex_idx in ref_tex {
                if let Some(tex) = t_arr.get(tex_idx) {
                    insert_tex_sources(tex, &mut ref_images);
                }
            }
        }
    } else {
        ref_images.extend(0..images_val.len());
    }

    let decoded_images: Vec<Option<Arc<TextureImage>>> = images_val
        .iter()
        .enumerate()
        .map(|(img_idx, img)| {
            if !ref_images.contains(&img_idx) {
                return None;
            }
            let raw_bytes: Option<Vec<u8>> = if let Some(bv_idx) = img.get("bufferView").and_then(|v| v.as_u64()) {
                get_buffer_view_slice(buffers, buffer_views, bv_idx as usize)
                    .ok()
                    .map(|s| s.to_vec())
            } else if let Some(uri) = img.get("uri").and_then(|v| v.as_str()) {
                if let Some((_, b64)) = uri.split_once(";base64,") {
                    base64::engine::general_purpose::STANDARD.decode(b64.trim()).ok()
                } else {
                    opts.read_sidecar_bytes(uri).ok()
                }
            } else {
                None
            };
            raw_bytes
                .and_then(|b| TextureImage::from_image_bytes_resized(&b, max_dim).ok())
                .map(Arc::new)
        })
        .collect();

    if let Some(t_arr) = tex_arr {
        t_arr
            .iter()
            .map(|tex| {
                let primary_img = tex
                    .get("source")
                    .and_then(|v| v.as_u64())
                    .and_then(|img_idx| decoded_images.get(img_idx as usize))
                    .and_then(|opt| opt.as_ref().map(Arc::clone));
                let image = primary_img
                    .or_else(|| {
                        tex.get("extensions")
                            .and_then(|e| e.get("EXT_texture_webp"))
                            .and_then(|d| d.get("source"))
                            .and_then(|v| v.as_u64())
                            .and_then(|img_idx| decoded_images.get(img_idx as usize))
                            .and_then(|opt| opt.as_ref().map(Arc::clone))
                    })
                    .or_else(|| {
                        tex.get("extensions")
                            .and_then(|e| e.get("MSFT_texture_dds"))
                            .and_then(|d| d.get("source"))
                            .and_then(|v| v.as_u64())
                            .and_then(|img_idx| decoded_images.get(img_idx as usize))
                            .and_then(|opt| opt.as_ref().map(Arc::clone))
                    })?;
                let sampler = tex
                    .get("sampler")
                    .and_then(|v| v.as_u64())
                    .and_then(|s_idx| samplers_arr.and_then(|a| a.get(s_idx as usize)));
                let wrap_s = sampler
                    .and_then(|s| s.get("wrapS"))
                    .and_then(|v| v.as_u64())
                    .map(TextureWrap::from_gltf)
                    .unwrap_or(TextureWrap::Repeat);
                let wrap_t = sampler
                    .and_then(|s| s.get("wrapT"))
                    .and_then(|v| v.as_u64())
                    .map(TextureWrap::from_gltf)
                    .unwrap_or(TextureWrap::Repeat);
                Some(LoadedGltfTexture {
                    image,
                    wrap_s,
                    wrap_t,
                })
            })
            .collect()
    } else {
        decoded_images
            .into_iter()
            .map(|opt| {
                opt.map(|image| LoadedGltfTexture {
                    image,
                    wrap_s: TextureWrap::Repeat,
                    wrap_t: TextureWrap::Repeat,
                })
            })
            .collect()
    }
}

fn parse_texture_binding(
    tex_info: &Value,
    textures: &[Option<LoadedGltfTexture>],
) -> Option<TextureBinding> {
    let tex_idx = tex_info.get("index").and_then(|v| v.as_u64())? as usize;
    let loaded = textures.get(tex_idx)?.as_ref()?;
    let mut transform = UvTransform {
        tex_coord: tex_info
            .get("texCoord")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
            .min(1) as u8,
        ..UvTransform::default()
    };
    if let Some(xform) = tex_info
        .get("extensions")
        .and_then(|e| e.get("KHR_texture_transform"))
    {
        if let Some(off) = xform.get("offset").and_then(|v| v.as_array()).filter(|a| a.len() == 2) {
            transform.offset = [
                off[0].as_f64().unwrap_or(0.0) as f32,
                off[1].as_f64().unwrap_or(0.0) as f32,
            ];
        }
        if let Some(sc) = xform.get("scale").and_then(|v| v.as_array()).filter(|a| a.len() == 2) {
            transform.scale = [
                sc[0].as_f64().unwrap_or(1.0) as f32,
                sc[1].as_f64().unwrap_or(1.0) as f32,
            ];
        }
        if let Some(rot) = xform.get("rotation").and_then(|v| v.as_f64()) {
            transform.rotation = rot as f32;
        }
        if let Some(tc) = xform.get("texCoord").and_then(|v| v.as_u64()) {
            transform.tex_coord = tc.min(1) as u8;
        }
    }
    Some(TextureBinding {
        image: Arc::clone(&loaded.image),
        wrap_s: loaded.wrap_s,
        wrap_t: loaded.wrap_t,
        transform,
    })
}

fn get_buffer_view_slice<'a>(
    buffers: &'a [Vec<u8>],
    buffer_views: &[Value],
    bv_idx: usize,
) -> Result<&'a [u8], String> {
    let bv = buffer_views
        .get(bv_idx)
        .ok_or_else(|| format!("glTF bufferView[{bv_idx}] out of bounds"))?;
    let buf_idx = bv
        .get("buffer")
        .and_then(|v| v.as_u64())
        .ok_or("glTF bufferView missing buffer")? as usize;
    let buf = buffers
        .get(buf_idx)
        .ok_or_else(|| format!("glTF buffer[{buf_idx}] out of bounds"))?;
    let offset = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let len = bv
        .get("byteLength")
        .and_then(|v| v.as_u64())
        .ok_or("glTF bufferView missing byteLength")? as usize;
    let end = offset
        .checked_add(len)
        .ok_or("glTF bufferView byte range overflow")?;
    if end > buf.len() {
        return Err(format!(
            "glTF bufferView[{bv_idx}] range {offset}..{end} exceeds buffer len {}",
            buf.len()
        ));
    }
    Ok(&buf[offset..end])
}

fn read_accessor_f32_vecs<const N: usize>(
    buffers: &[Vec<u8>],
    buffer_views: &[Value],
    accessors: &[Value],
    acc_idx: usize,
) -> Result<Vec<[f32; N]>, String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("glTF accessor[{acc_idx}] out of bounds"))?;
    let count = acc
        .get("count")
        .and_then(|v| v.as_u64())
        .ok_or("glTF accessor missing count")? as usize;
    if count > MAX_MESH_ACCESSOR_ELEMENTS {
        return Err(format!(
            "glTF accessor[{acc_idx}] count {count} exceeds cap {MAX_MESH_ACCESSOR_ELEMENTS}"
        ));
    }
    let comp_type = acc
        .get("componentType")
        .and_then(|v| v.as_u64())
        .ok_or("glTF accessor missing componentType")? as u32;
    let normalized = acc
        .get("normalized")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let acc_type = acc
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or("glTF accessor missing type")?;
    let comps = match acc_type {
        "SCALAR" => 1usize,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        other => return Err(format!("Unsupported glTF accessor type '{other}'")),
    };
    let bv_idx = acc
        .get("bufferView")
        .and_then(|v| v.as_u64())
        .ok_or("glTF accessor missing bufferView")? as usize;
    let bv = buffer_views
        .get(bv_idx)
        .ok_or_else(|| format!("glTF bufferView[{bv_idx}] out of bounds"))?;
    let slice = get_buffer_view_slice(buffers, buffer_views, bv_idx)?;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let elem_sz = match comp_type {
        5120 | 5121 => 1usize,
        5122 | 5123 => 2usize,
        5125 | 5126 => 4usize,
        other => return Err(format!("Unsupported glTF componentType {other}")),
    };
    let tight_stride = comps * elem_sz;
    let stride = bv
        .get("byteStride")
        .and_then(|v| v.as_u64())
        .map(|s| s as usize)
        .unwrap_or(tight_stride)
        .max(tight_stride);

    if count > 0 {
        let last_off = (count - 1)
            .checked_mul(stride)
            .and_then(|o| acc_off.checked_add(o))
            .and_then(|o| o.checked_add(tight_stride))
            .ok_or("glTF accessor byte range overflow")?;
        if last_off > slice.len() {
            return Err("glTF accessor payload truncated".to_string());
        }
    }

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = acc_off + i * stride;
        let mut item = [0.0f32; N];
        for c in 0..N.min(comps) {
            let off = base + c * elem_sz;
            item[c] = match comp_type {
                5126 => f32::from_le_bytes(slice[off..off + 4].try_into().unwrap()),
                5121 => {
                    let v = slice[off] as f32;
                    if normalized { v / 255.0 } else { v }
                }
                5120 => {
                    let v = (slice[off] as i8) as f32;
                    if normalized { (v / 127.0).max(-1.0) } else { v }
                }
                5123 => {
                    let v = u16::from_le_bytes(slice[off..off + 2].try_into().unwrap()) as f32;
                    if normalized { v / 65535.0 } else { v }
                }
                5122 => {
                    let v = i16::from_le_bytes(slice[off..off + 2].try_into().unwrap()) as f32;
                    if normalized { (v / 32767.0).max(-1.0) } else { v }
                }
                5125 => u32::from_le_bytes(slice[off..off + 4].try_into().unwrap()) as f32,
                _ => 0.0,
            };
        }
        out.push(item);
    }
    Ok(out)
}

fn read_accessor_indices(
    buffers: &[Vec<u8>],
    buffer_views: &[Value],
    accessors: &[Value],
    acc_idx: usize,
) -> Result<Vec<u32>, String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("glTF index accessor[{acc_idx}] out of bounds"))?;
    let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    if count > MAX_MESH_ACCESSOR_ELEMENTS * 3 {
        return Err(format!("glTF index count {count} exceeds safety cap"));
    }
    let comp_type = acc.get("componentType").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let bv_idx = acc
        .get("bufferView")
        .and_then(|v| v.as_u64())
        .ok_or("glTF index accessor missing bufferView")? as usize;
    let slice = get_buffer_view_slice(buffers, buffer_views, bv_idx)?;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let elem_sz = match comp_type {
        5121 => 1usize,
        5123 => 2usize,
        5125 => 4usize,
        other => return Err(format!("Unsupported glTF index componentType {other}")),
    };
    let end = count
        .checked_mul(elem_sz)
        .and_then(|n| acc_off.checked_add(n))
        .ok_or("glTF index buffer range overflow")?;
    if end > slice.len() {
        return Err("glTF index buffer truncated".to_string());
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let off = acc_off + i * elem_sz;
        let idx = match comp_type {
            5121 => slice[off] as u32,
            5123 => u16::from_le_bytes(slice[off..off + 2].try_into().unwrap()) as u32,
            5125 => u32::from_le_bytes(slice[off..off + 4].try_into().unwrap()),
            _ => 0,
        };
        out.push(idx);
    }
    Ok(out)
}

fn decode_gltf_gaussian_primitive(
    prim: &Value,
    buffers: &[Vec<u8>],
    buffer_views: &[Value],
    accessors: &[Value],
    world_m: Mat4,
) -> Result<(Vec<SplatGpu>, u8, Vec<f32>), String> {
    let attrs = prim
        .get("attributes")
        .and_then(|v| v.as_object())
        .ok_or("glTF Gaussian primitive missing attributes")?;
    let get_attr = |names: &[&str]| -> Option<usize> {
        for &n in names {
            if let Some(idx) = attrs.get(n).and_then(|v| v.as_u64()) {
                return Some(idx as usize);
            }
        }
        None
    };

    let pos_idx = get_attr(&["POSITION"]).ok_or("glTF Gaussian primitive missing POSITION")?;
    let positions = read_accessor_f32_vecs::<3>(buffers, buffer_views, accessors, pos_idx)?;
    let n = positions.len();

    let rotations = get_attr(&["KHR_gaussian_splatting:ROTATION", "_ROTATION"])
        .map(|i| read_accessor_f32_vecs::<4>(buffers, buffer_views, accessors, i))
        .transpose()?;
    let scales = get_attr(&["KHR_gaussian_splatting:SCALE", "_SCALE"])
        .map(|i| read_accessor_f32_vecs::<3>(buffers, buffer_views, accessors, i))
        .transpose()?;
    let opacities = get_attr(&["KHR_gaussian_splatting:OPACITY", "_OPACITY"])
        .map(|i| read_accessor_f32_vecs::<1>(buffers, buffer_views, accessors, i))
        .transpose()?;
    let sh0 = get_attr(&[
        "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0",
        "_SH_DEGREE_0_COEF_0",
    ])
    .map(|i| read_accessor_f32_vecs::<3>(buffers, buffer_views, accessors, i))
    .transpose()?;
    let colors = get_attr(&["COLOR_0"])
        .map(|i| read_accessor_f32_vecs::<4>(buffers, buffer_views, accessors, i))
        .transpose()?;

    // Read optional KHR_gaussian_splatting SH_DEGREE_1..3 coefficients.
    let mut sh_coef_vecs: Vec<Vec<[f32; 3]>> = Vec::new();
    let mut sh_degree: u8 = 0;
    let degree_specs: [(u8, usize); 3] = [(1, 3), (2, 5), (3, 7)];
    for (deg, count_for_deg) in degree_specs {
        let mut level_vecs: Vec<Vec<[f32; 3]>> = Vec::with_capacity(count_for_deg);
        let mut ok_level = true;
        for m in 0..count_for_deg {
            let k1 = format!("KHR_gaussian_splatting:SH_DEGREE_{deg}_COEF_{m}");
            let k2 = format!("_SH_DEGREE_{deg}_COEF_{m}");
            if let Some(acc_i) = get_attr(&[k1.as_str(), k2.as_str()]) {
                if let Ok(v) = read_accessor_f32_vecs::<3>(buffers, buffer_views, accessors, acc_i) {
                    if v.len() == n {
                        level_vecs.push(v);
                        continue;
                    }
                }
            }
            ok_level = false;
            break;
        }
        if ok_level {
            sh_coef_vecs.extend(level_vecs);
            sh_degree = deg;
        } else {
            break;
        }
    }

    let sh_k = sh_coef_vecs.len();
    let mut sh_f32 = Vec::with_capacity(if sh_degree > 0 { n * sh_k * 3 } else { 0 });
    let mut out = Vec::with_capacity(n);
    let mut decoded_scales = Vec::with_capacity(n);
    for i in 0..n {
        let pos = Vec3::from(positions[i]);
        let quat = rotations
            .as_ref()
            .and_then(|r| r.get(i))
            .map(|q| crate::codecs::safe_normalize_quat(Quat::from_xyzw(q[0], q[1], q[2], q[3])))
            .unwrap_or(Quat::IDENTITY);
        let scale = scales
            .as_ref()
            .and_then(|s| s.get(i))
            .map(|sv| Vec3::new(sv[0].exp(), sv[1].exp(), sv[2].exp()))
            .unwrap_or(Vec3::splat(0.04));
        let opacity = opacities
            .as_ref()
            .and_then(|o| o.get(i))
            .map(|ov| {
                // Ratified KHR_gaussian_splatting stores linear [0,1] OR logit; detect logit cleanly
                let v = ov[0];
                if (0.0..=1.0).contains(&v) {
                    v
                } else {
                    1.0 / (1.0 + (-v).exp())
                }
            })
            .unwrap_or(0.95);
        let rgb = if let Some(dc) = sh0.as_ref().and_then(|v| v.get(i)) {
            [
                ((0.5 + SH_C0 * dc[0]).clamp(0.0, 1.0) * 255.0).round() as u8,
                ((0.5 + SH_C0 * dc[1]).clamp(0.0, 1.0) * 255.0).round() as u8,
                ((0.5 + SH_C0 * dc[2]).clamp(0.0, 1.0) * 255.0).round() as u8,
            ]
        } else if let Some(c) = colors.as_ref().and_then(|v| v.get(i)) {
            [
                linear_to_srgb_u8(c[0]),
                linear_to_srgb_u8(c[1]),
                linear_to_srgb_u8(c[2]),
            ]
        } else {
            [210, 210, 210]
        };

        if sh_degree > 0 {
            for cvec in &sh_coef_vecs {
                let c = cvec[i];
                sh_f32.push(c[0]);
                sh_f32.push(c[1]);
                sh_f32.push(c[2]);
            }
        }

        let s = splat_from_gaussian(
            pos,
            scale,
            quat,
            rgb,
            opacity,
            FootprintShape::SoftGaussian,
            (i & 0xFF) as u8,
        );
        decoded_scales.push(scale);
        out.push(s);
    }
    crate::codecs::normal_orient::orient_and_denoise_inferred_normals(&mut out, &decoded_scales);
    for s in &mut out {
        *s = s.transformed(world_m);
    }
    Ok((out, sh_degree, sh_f32))
}

fn read_accessor_u16_vecs<const N: usize>(
    buffers: &[Vec<u8>],
    buffer_views: &[Value],
    accessors: &[Value],
    acc_idx: usize,
) -> Result<Vec<[u16; N]>, String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("glTF accessor[{acc_idx}] out of bounds"))?;
    let count = acc
        .get("count")
        .and_then(|v| v.as_u64())
        .ok_or("glTF accessor missing count")? as usize;
    if count > MAX_MESH_ACCESSOR_ELEMENTS {
        return Err(format!(
            "glTF accessor[{acc_idx}] count {count} exceeds cap {MAX_MESH_ACCESSOR_ELEMENTS}"
        ));
    }
    let comp_type = acc
        .get("componentType")
        .and_then(|v| v.as_u64())
        .ok_or("glTF accessor missing componentType")? as u32;
    let acc_type = acc
        .get("type")
        .and_then(|v| v.as_str())
        .ok_or("glTF accessor missing type")?;
    let comps = match acc_type {
        "SCALAR" => 1usize,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        other => return Err(format!("Unsupported glTF accessor type '{other}'")),
    };
    let bv_idx = acc
        .get("bufferView")
        .and_then(|v| v.as_u64())
        .ok_or("glTF accessor missing bufferView")? as usize;
    let bv = buffer_views
        .get(bv_idx)
        .ok_or_else(|| format!("glTF bufferView[{bv_idx}] out of bounds"))?;
    let slice = get_buffer_view_slice(buffers, buffer_views, bv_idx)?;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let elem_sz = match comp_type {
        5121 => 1usize,
        5123 => 2usize,
        5125 => 4usize,
        other => return Err(format!("Unsupported glTF joint componentType {other}")),
    };
    let tight_stride = comps * elem_sz;
    let stride = bv
        .get("byteStride")
        .and_then(|v| v.as_u64())
        .map(|s| s as usize)
        .unwrap_or(tight_stride)
        .max(tight_stride);
    if count > 0 {
        let last_off = (count - 1)
            .checked_mul(stride)
            .and_then(|o| acc_off.checked_add(o))
            .and_then(|o| o.checked_add(tight_stride))
            .ok_or("glTF accessor byte range overflow")?;
        if last_off > slice.len() {
            return Err("glTF accessor payload truncated".to_string());
        }
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = acc_off + i * stride;
        let mut item = [0u16; N];
        for c in 0..N.min(comps) {
            let off = base + c * elem_sz;
            item[c] = match comp_type {
                5121 => slice[off] as u16,
                5123 => u16::from_le_bytes(slice[off..off + 2].try_into().unwrap()),
                5125 => u32::from_le_bytes(slice[off..off + 4].try_into().unwrap()).min(u16::MAX as u32) as u16,
                _ => 0,
            };
        }
        out.push(item);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn decode_gltf_triangle_primitive(
    prim: &Value,
    mode: u64,
    buffers: &[Vec<u8>],
    buffer_views: &[Value],
    accessors: &[Value],
    materials: &[Value],
    textures: &[Option<LoadedGltfTexture>],
    mat_table: &mut GltfMaterialTable,
    world_m: Mat4,
) -> Result<Option<MeshPrimitive>, String> {
    let Some(attrs) = prim.get("attributes").and_then(|v| v.as_object()) else {
        return Ok(None);
    };
    let Some(pos_idx) = attrs.get("POSITION").and_then(|v| v.as_u64()) else {
        return Ok(None);
    };
    let raw_pos = read_accessor_f32_vecs::<3>(buffers, buffer_views, accessors, pos_idx as usize)?;
    if raw_pos.is_empty() {
        return Ok(None);
    }

    let a_mat = glam::Mat3::from_mat4(world_m);
    let det_a = a_mat.determinant();
    let mirrored_transform = det_a < -1e-6;
    let n_mat = if det_a.abs() > 1e-6 {
        a_mat.inverse().transpose()
    } else {
        a_mat
    };
    let mut positions: Vec<Vec3> = raw_pos
        .iter()
        .map(|p| world_m.transform_point3(Vec3::from(*p)))
        .collect();
    let mut normals: Vec<Vec3> = attrs
        .get("NORMAL")
        .and_then(|v| v.as_u64())
        .and_then(|i| read_accessor_f32_vecs::<3>(buffers, buffer_views, accessors, i as usize).ok())
        .map(|ns| {
            ns.iter()
                .map(|n| (n_mat * Vec3::from(*n)).normalize_or_zero())
                .collect()
        })
        .unwrap_or_default();
    let mut tangents: Vec<[f32; 4]> = attrs
        .get("TANGENT")
        .and_then(|v| v.as_u64())
        .and_then(|i| read_accessor_f32_vecs::<4>(buffers, buffer_views, accessors, i as usize).ok())
        .map(|ts| {
            ts.iter()
                .map(|t| {
                    let v = (a_mat * Vec3::new(t[0], t[1], t[2])).normalize_or_zero();
                    let raw_sign = if t[3] < 0.0 { -1.0 } else { 1.0 };
                    let sign = if mirrored_transform { -raw_sign } else { raw_sign };
                    [v.x, v.y, v.z, sign]
                })
                .collect()
        })
        .unwrap_or_default();
    let mut uvs: Vec<Vec2> = attrs
        .get("TEXCOORD_0")
        .and_then(|v| v.as_u64())
        .and_then(|i| read_accessor_f32_vecs::<2>(buffers, buffer_views, accessors, i as usize).ok())
        .map(|us| us.iter().map(|u| Vec2::new(u[0], u[1])).collect())
        .unwrap_or_default();
    let mut uvs1: Vec<Vec2> = attrs
        .get("TEXCOORD_1")
        .and_then(|v| v.as_u64())
        .and_then(|i| read_accessor_f32_vecs::<2>(buffers, buffer_views, accessors, i as usize).ok())
        .map(|us| us.iter().map(|u| Vec2::new(u[0], u[1])).collect())
        .unwrap_or_default();
    // Keep COLOR_0 in linear RGB space (glTF 2.0 spec) so mesh_to_splats multiplies linearly!
    let mut colors: Vec<[f32; 4]> = attrs
        .get("COLOR_0")
        .and_then(|v| v.as_u64())
        .and_then(|i| {
            let acc_type = accessors
                .get(i as usize)
                .and_then(|a| a.get("type"))
                .and_then(|t| t.as_str())
                .unwrap_or("VEC4");
            let mut cs = read_accessor_f32_vecs::<4>(buffers, buffer_views, accessors, i as usize).ok()?;
            for c in &mut cs {
                c[0] = c[0].clamp(0.0, 1.0);
                c[1] = c[1].clamp(0.0, 1.0);
                c[2] = c[2].clamp(0.0, 1.0);
                if acc_type == "VEC3" {
                    c[3] = 1.0;
                } else {
                    c[3] = c[3].clamp(0.0, 1.0);
                }
            }
            Some(cs)
        })
        .unwrap_or_default();
    let mut joints: Vec<[u16; 4]> = attrs
        .get("JOINTS_0")
        .and_then(|v| v.as_u64())
        .and_then(|i| read_accessor_u16_vecs::<4>(buffers, buffer_views, accessors, i as usize).ok())
        .unwrap_or_default();
    let mut weights: Vec<[f32; 4]> = attrs
        .get("WEIGHTS_0")
        .and_then(|v| v.as_u64())
        .and_then(|i| read_accessor_f32_vecs::<4>(buffers, buffer_views, accessors, i as usize).ok())
        .unwrap_or_default();

    let raw_indices: Vec<u32> = if let Some(idx_acc) = prim.get("indices").and_then(|v| v.as_u64()) {
        read_accessor_indices(buffers, buffer_views, accessors, idx_acc as usize)?
    } else {
        (0..positions.len() as u32).collect()
    };

    // Expand TRIANGLE_STRIP (5), TRIANGLE_FAN (6), and LINES (1/2/3) into standard TRIANGLES!
    let mut indices: Vec<u32> = match mode {
        4 => raw_indices,
        5 => {
            // TRIANGLE_STRIP with alternating winding
            let mut tri_idx = Vec::with_capacity(raw_indices.len().saturating_sub(2) * 3);
            for i in 0..raw_indices.len().saturating_sub(2) {
                let (a, b, c) = if i % 2 == 0 {
                    (raw_indices[i], raw_indices[i + 1], raw_indices[i + 2])
                } else {
                    (raw_indices[i + 1], raw_indices[i], raw_indices[i + 2])
                };
                if a != b && b != c && c != a {
                    tri_idx.push(a);
                    tri_idx.push(b);
                    tri_idx.push(c);
                }
            }
            tri_idx
        }
        6 => {
            // TRIANGLE_FAN
            let mut tri_idx = Vec::with_capacity(raw_indices.len().saturating_sub(2) * 3);
            if raw_indices.len() >= 3 {
                let root_v = raw_indices[0];
                for i in 1..(raw_indices.len() - 1) {
                    let b = raw_indices[i];
                    let c = raw_indices[i + 1];
                    if root_v != b && b != c && c != root_v {
                        tri_idx.push(root_v);
                        tri_idx.push(b);
                        tri_idx.push(c);
                    }
                }
            }
            tri_idx
        }
        1 | 2 | 3 => {
            // LINES (1), LINE_LOOP (2), LINE_STRIP (3) -> thin crossed-ribbon triangles
            let mut segs: Vec<(u32, u32)> = Vec::new();
            match mode {
                1 => {
                    for pair in raw_indices.chunks_exact(2) {
                        segs.push((pair[0], pair[1]));
                    }
                }
                2 => {
                    for i in 0..raw_indices.len() {
                        let a = raw_indices[i];
                        let b = raw_indices[(i + 1) % raw_indices.len()];
                        if raw_indices.len() >= 2 {
                            segs.push((a, b));
                        }
                    }
                }
                3 => {
                    for i in 0..raw_indices.len().saturating_sub(1) {
                        segs.push((raw_indices[i], raw_indices[i + 1]));
                    }
                }
                _ => {}
            }
            if segs.is_empty() {
                return Ok(None);
            }
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            for &p in &positions {
                if p.is_finite() {
                    bmin = bmin.min(p);
                    bmax = bmax.max(p);
                }
            }
            let r = ((bmax - bmin).length() * 0.004).clamp(0.002, 0.05);
            let mut rib_pos = Vec::with_capacity(segs.len() * 4);
            let mut rib_nrm = Vec::with_capacity(segs.len() * 4);
            let mut rib_col = Vec::with_capacity(if colors.len() == positions.len() {
                segs.len() * 4
            } else {
                0
            });
            let mut rib_idx = Vec::with_capacity(segs.len() * 6);
            let has_c = colors.len() == positions.len();
            for (ia, ib) in segs {
                let (ua, ub) = (ia as usize, ib as usize);
                if ua >= positions.len() || ub >= positions.len() {
                    continue;
                }
                let pa = positions[ua];
                let pb = positions[ub];
                let dir = (pb - pa).normalize_or_zero();
                if dir.length_squared() < 1e-6 {
                    continue;
                }
                let ref_up = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
                let side = dir.cross(ref_up).normalize_or_zero() * r;
                let n = side.cross(dir).normalize_or_zero();
                let base = rib_pos.len() as u32;
                rib_pos.push(pa - side);
                rib_pos.push(pa + side);
                rib_pos.push(pb + side);
                rib_pos.push(pb - side);
                for _ in 0..4 {
                    rib_nrm.push(n);
                }
                if has_c {
                    let ca = colors[ua];
                    let cb = colors[ub];
                    rib_col.push(ca);
                    rib_col.push(ca);
                    rib_col.push(cb);
                    rib_col.push(cb);
                }
                rib_idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            }
            positions = rib_pos;
            normals = rib_nrm;
            tangents.clear();
            uvs.clear();
            uvs1.clear();
            colors = rib_col;
            joints.clear();
            weights.clear();
            rib_idx
        }
        _ => return Ok(None),
    };
    if indices.len() < 3 {
        return Ok(None);
    }

    // Negative-determinant (mirrored) node transforms invert triangle winding in world space.
    // Swap (i1, i2) on non-line triangle primitives so geometric face normals match outward normals.
    if mirrored_transform && !matches!(mode, 1 | 2 | 3) {
        for tri in indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }

    let mut base_color = [1.0f32; 4];
    let mut texture: Option<TextureBinding> = None;
    let mut normal_texture: Option<TextureBinding> = None;
    let mut normal_scale = 1.0f32;
    let mut emissive_texture: Option<TextureBinding> = None;
    let mut emissive_factor = [0.0f32; 3];
    let mut metallic_roughness_texture: Option<TextureBinding> = None;
    let mut metallic_factor = 1.0f32;
    let mut roughness_factor = 1.0f32;
    let mut specular_glossiness_texture: Option<TextureBinding> = None;
    let mut specular_factor = [1.0f32; 3];
    let mut glossiness_factor = 1.0f32;
    let mut clearcoat_texture: Option<TextureBinding> = None;
    let mut clearcoat_factor = 0.0f32;
    let mut transmission_texture: Option<TextureBinding> = None;
    let mut transmission_factor = 0.0f32;
    let mut occlusion_texture: Option<TextureBinding> = None;
    let mut occlusion_strength = 1.0f32;
    let mut alpha_mode = AlphaMode::Opaque;
    let mut alpha_cutoff = 0.5f32;
    let mut double_sided = matches!(mode, 1 | 2 | 3);
    let mut gltf_material_idx: Option<usize> = None;
    let mut material_slot: u16 = 0;
    let mut emissive_material_slot: Option<u16> = None;
    if let Some(mat_idx) = prim.get("material").and_then(|v| v.as_u64()) {
        let m_idx = mat_idx as usize;
        if let Some(mat) = materials.get(m_idx) {
            gltf_material_idx = Some(m_idx);
            if let Some(pbr) = mat.get("pbrMetallicRoughness") {
                if let Some(bcf) = pbr.get("baseColorFactor").and_then(|v| v.as_array()) {
                    if bcf.len() == 4 {
                        // Keep glTF 2.0 baseColorFactor in linear RGB space!
                        base_color = [
                            (bcf[0].as_f64().unwrap_or(1.0) as f32).clamp(0.0, 1.0),
                            (bcf[1].as_f64().unwrap_or(1.0) as f32).clamp(0.0, 1.0),
                            (bcf[2].as_f64().unwrap_or(1.0) as f32).clamp(0.0, 1.0),
                            (bcf[3].as_f64().unwrap_or(1.0) as f32).clamp(0.0, 1.0),
                        ];
                    }
                }
                if let Some(bc_tex) = pbr.get("baseColorTexture") {
                    texture = parse_texture_binding(bc_tex, textures);
                }
                if let Some(mr_tex) = pbr.get("metallicRoughnessTexture") {
                    metallic_roughness_texture = parse_texture_binding(mr_tex, textures);
                }
                if let Some(mf) = pbr.get("metallicFactor").and_then(|v| v.as_f64()) {
                    metallic_factor = (mf as f32).clamp(0.0, 1.0);
                }
                if let Some(rf) = pbr.get("roughnessFactor").and_then(|v| v.as_f64()) {
                    roughness_factor = (rf as f32).clamp(0.04, 1.0);
                }
            } else if let Some(sg) = mat
                .get("extensions")
                .and_then(|e| e.get("KHR_materials_pbrSpecularGlossiness"))
            {
                if let Some(df) = sg.get("diffuseFactor").and_then(|v| v.as_array()) {
                    if df.len() == 4 {
                        base_color = [
                            (df[0].as_f64().unwrap_or(1.0) as f32).clamp(0.0, 1.0),
                            (df[1].as_f64().unwrap_or(1.0) as f32).clamp(0.0, 1.0),
                            (df[2].as_f64().unwrap_or(1.0) as f32).clamp(0.0, 1.0),
                            (df[3].as_f64().unwrap_or(1.0) as f32).clamp(0.0, 1.0),
                        ];
                    }
                }
                if let Some(d_tex) = sg.get("diffuseTexture") {
                    texture = parse_texture_binding(d_tex, textures);
                }
                if let Some(sg_tex) = sg.get("specularGlossinessTexture") {
                    specular_glossiness_texture = parse_texture_binding(sg_tex, textures);
                }
                (specular_factor, glossiness_factor) = spec_gloss_factors(sg);
            }
            if let Some(exts) = mat.get("extensions") {
                if let Some(cc) = exts.get("KHR_materials_clearcoat") {
                    clearcoat_factor = cc
                        .get("clearcoatFactor")
                        .and_then(|v| v.as_f64())
                        .map(|v| (v as f32).clamp(0.0, 1.0))
                        .unwrap_or(0.0);
                    if let Some(cc_tex) = cc.get("clearcoatTexture") {
                        clearcoat_texture = parse_texture_binding(cc_tex, textures);
                    }
                }
                if let Some(tr) = exts.get("KHR_materials_transmission") {
                    transmission_factor = tr
                        .get("transmissionFactor")
                        .and_then(|v| v.as_f64())
                        .map(|v| (v as f32).clamp(0.0, 1.0))
                        .unwrap_or(0.0);
                    if let Some(tr_tex) = tr.get("transmissionTexture") {
                        transmission_texture = parse_texture_binding(tr_tex, textures);
                    }
                }
            }
            if let Some(ntex) = mat.get("normalTexture") {
                normal_texture = parse_texture_binding(ntex, textures);
                if let Some(sc) = ntex.get("scale").and_then(|v| v.as_f64()) {
                    normal_scale = (sc as f32).clamp(0.0, 4.0);
                }
            }
            if let Some(otex) = mat.get("occlusionTexture") {
                occlusion_texture = parse_texture_binding(otex, textures);
                if let Some(st) = otex.get("strength").and_then(|v| v.as_f64()) {
                    occlusion_strength = (st as f32).clamp(0.0, 1.0);
                }
            }
            if let Some(etex) = mat.get("emissiveTexture") {
                emissive_texture = parse_texture_binding(etex, textures);
            }
            if let Some(ef) = mat.get("emissiveFactor").and_then(|v| v.as_array()) {
                if ef.len() == 3 {
                    emissive_factor = [
                        (ef[0].as_f64().unwrap_or(0.0) as f32).max(0.0),
                        (ef[1].as_f64().unwrap_or(0.0) as f32).max(0.0),
                        (ef[2].as_f64().unwrap_or(0.0) as f32).max(0.0),
                    ];
                }
            }
            alpha_mode = match mat.get("alphaMode").and_then(|v| v.as_str()).unwrap_or("OPAQUE") {
                "MASK" => AlphaMode::Mask,
                "BLEND" => AlphaMode::Blend,
                _ => AlphaMode::Opaque,
            };
            if let Some(ac) = mat.get("alphaCutoff").and_then(|v| v.as_f64()) {
                alpha_cutoff = (ac as f32).clamp(0.01, 0.99);
            }
            double_sided = double_sided
                || mat
                    .get("doubleSided")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);

            let (slot, em_slot) = mat_table.resolve_or_insert(
                m_idx,
                mat,
                emissive_texture.is_some(),
            );
            material_slot = slot;
            emissive_material_slot = em_slot;
            // One mapped primitive enables the PBR sideband for the whole mesh.
            // Unmapped materials must still use their resolved slot values there.
            if metallic_roughness_texture.is_none() && specular_glossiness_texture.is_none() {
                let params = mat_table.materials[slot as usize].pbr_params;
                metallic_factor = params[0];
                roughness_factor = params[1];
            }
        }
    }

    Ok(Some(MeshPrimitive {
        positions,
        normals,
        tangents,
        uvs,
        uvs1,
        colors,
        joints,
        weights,
        indices,
        base_color,
        texture,
        normal_texture,
        normal_scale,
        emissive_texture,
        emissive_factor,
        metallic_roughness_texture,
        metallic_factor,
        roughness_factor,
        specular_glossiness_texture,
        specular_factor,
        glossiness_factor,
        clearcoat_texture,
        clearcoat_factor,
        transmission_texture,
        transmission_factor,
        occlusion_texture,
        occlusion_strength,
        alpha_mode,
        alpha_cutoff,
        double_sided,
        gltf_material_idx,
        material_slot,
        emissive_material_slot,
    }))
}

/// Read a glTF `MAT4` f32 accessor (16 column-major floats per entry, used for `inverseBindMatrices`).
fn read_accessor_mat4s(
    buffers: &[Vec<u8>],
    buffer_views: &[Value],
    accessors: &[Value],
    acc_idx: usize,
) -> Result<Vec<Mat4>, String> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| format!("glTF MAT4 accessor[{acc_idx}] out of bounds"))?;
    let count = acc
        .get("count")
        .and_then(|v| v.as_u64())
        .ok_or("glTF MAT4 accessor missing count")? as usize;
    if count > 4096 {
        return Err(format!("glTF skin bone count {count} exceeds cap 4096"));
    }
    let bv_idx = acc
        .get("bufferView")
        .and_then(|v| v.as_u64())
        .ok_or("glTF MAT4 accessor missing bufferView")? as usize;
    let bv = buffer_views
        .get(bv_idx)
        .ok_or_else(|| format!("glTF bufferView[{bv_idx}] out of bounds"))?;
    let slice = get_buffer_view_slice(buffers, buffer_views, bv_idx)?;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let stride = bv
        .get("byteStride")
        .and_then(|v| v.as_u64())
        .map(|s| s as usize)
        .unwrap_or(64)
        .max(64);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = acc_off + i * stride;
        if base + 64 > slice.len() {
            return Err("glTF MAT4 accessor payload truncated".to_string());
        }
        let mut cols = [0.0f32; 16];
        for (k, dst) in cols.iter_mut().enumerate() {
            let off = base + k * 4;
            *dst = f32::from_le_bytes(slice[off..off + 4].try_into().unwrap());
        }
        let m = Mat4::from_cols_array(&cols);
        out.push(if m.is_finite() { m } else { Mat4::IDENTITY });
    }
    Ok(out)
}

/// Extract TRS `(translation, rotation, scale)` from a glTF node (supporting both TRS and `matrix`).
fn parse_gltf_node_trs(node: &Value) -> (Vec3, Quat, Vec3) {
    if node.get("matrix").is_some() {
        let m = parse_gltf_node_matrix(node);
        let (s, r, t) = m.to_scale_rotation_translation();
        return (t, crate::codecs::safe_normalize_quat(r), s);
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
            )
        })
        .unwrap_or(Vec3::ZERO);
    let r = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| {
            crate::codecs::safe_normalize_quat(Quat::from_xyzw(
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
                a[3].as_f64().unwrap_or(1.0) as f32,
            ))
        })
        .unwrap_or(Quat::IDENTITY);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            Vec3::new(
                a[0].as_f64().unwrap_or(1.0) as f32,
                a[1].as_f64().unwrap_or(1.0) as f32,
                a[2].as_f64().unwrap_or(1.0) as f32,
            )
        })
        .unwrap_or(Vec3::ONE);
    (t, r, s)
}

/// Parse glTF 2.0 `skins[0]` into an `ImportedSkeleton` and a `gltf_node_idx -> bone_idx` lookup map.
fn parse_gltf_primary_skin(
    root: &Value,
    nodes: &[Value],
    buffers: &[Vec<u8>],
    buffer_views: &[Value],
    accessors: &[Value],
) -> (Option<ImportedSkeleton>, HashMap<usize, usize>) {
    let mut node_to_bone: HashMap<usize, usize> = HashMap::new();
    let Some(skin) = root
        .get("skins")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
    else {
        return (None, node_to_bone);
    };
    let Some(joints_arr) = skin.get("joints").and_then(|v| v.as_array()) else {
        return (None, node_to_bone);
    };
    if joints_arr.is_empty() {
        return (None, node_to_bone);
    }

    let joint_nodes: Vec<usize> = joints_arr
        .iter()
        .filter_map(|v| v.as_u64().map(|u| u as usize))
        .collect();
    if joint_nodes.is_empty() {
        return (None, node_to_bone);
    }
    for (bone_idx, &node_idx) in joint_nodes.iter().enumerate() {
        node_to_bone.insert(node_idx, bone_idx);
    }

    // Build parent node lookup from glTF scene graph `node.children`.
    let mut node_parent: HashMap<usize, usize> = HashMap::new();
    for (parent_idx, node) in nodes.iter().enumerate() {
        if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
            for ch in children {
                if let Some(ci) = ch.as_u64() {
                    node_parent.insert(ci as usize, parent_idx);
                }
            }
        }
    }

    let ibms = skin
        .get("inverseBindMatrices")
        .and_then(|v| v.as_u64())
        .and_then(|acc_i| read_accessor_mat4s(buffers, buffer_views, accessors, acc_i as usize).ok())
        .unwrap_or_default();

    let mut bones = Vec::with_capacity(joint_nodes.len());
    for (bone_idx, &node_idx) in joint_nodes.iter().enumerate() {
        let node = nodes.get(node_idx);
        let bone_name = node
            .and_then(|n| n.get("name"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("Bone_{bone_idx}"));
        let (rest_translation, rest_rotation, rest_scale) = node
            .map(parse_gltf_node_trs)
            .unwrap_or((Vec3::ZERO, Quat::IDENTITY, Vec3::ONE));
        // Walk up ancestors until we find another joint in this skin (handles non-joint helper nodes).
        let mut parent_bone = None;
        let mut walk = node_parent.get(&node_idx).copied();
        let mut hops = 0u32;
        while let Some(p_node) = walk {
            if hops > 64 {
                break;
            }
            hops += 1;
            if let Some(&p_bone) = node_to_bone.get(&p_node) {
                if p_bone != bone_idx {
                    parent_bone = Some(p_bone);
                }
                break;
            }
            walk = node_parent.get(&p_node).copied();
        }
        let inverse_bind_matrix = ibms.get(bone_idx).copied().unwrap_or(Mat4::IDENTITY);
        bones.push(ImportedBone {
            name: bone_name,
            parent: parent_bone,
            rest_translation,
            rest_rotation,
            rest_scale,
            inverse_bind_matrix,
        });
    }

    let skel_name = skin
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("ImportedSkeleton")
        .to_string();
    (
        Some(ImportedSkeleton {
            name: skel_name,
            bones,
        }),
        node_to_bone,
    )
}

/// Parse glTF 2.0 `animations[]` TRS tracks bound to joints in `node_to_bone`.
fn parse_gltf_animations(
    root: &Value,
    node_to_bone: &HashMap<usize, usize>,
    buffers: &[Vec<u8>],
    buffer_views: &[Value],
    accessors: &[Value],
) -> Vec<ImportedAnimClip> {
    let Some(anims) = root.get("animations").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut clips = Vec::with_capacity(anims.len());

    for (clip_idx, anim) in anims.iter().enumerate() {
        let Some(channels) = anim.get("channels").and_then(|v| v.as_array()) else {
            continue;
        };
        let Some(samplers) = anim.get("samplers").and_then(|v| v.as_array()) else {
            continue;
        };
        let clip_name = anim
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("Clip_{clip_idx}"));

        let mut tracks_by_bone: HashMap<usize, ImportedBoneTrack> = HashMap::new();
        let mut max_time = 0.0f32;

        for ch in channels {
            let Some(target) = ch.get("target") else {
                continue;
            };
            let Some(node_idx) = target.get("node").and_then(|v| v.as_u64()).map(|u| u as usize) else {
                continue;
            };
            let Some(&bone_idx) = node_to_bone.get(&node_idx) else {
                continue;
            };
            let Some(path) = target.get("path").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(sampler_idx) = ch.get("sampler").and_then(|v| v.as_u64()).map(|u| u as usize) else {
                continue;
            };
            let Some(sampler) = samplers.get(sampler_idx) else {
                continue;
            };
            let Some(in_acc) = sampler.get("input").and_then(|v| v.as_u64()).map(|u| u as usize) else {
                continue;
            };
            let Some(out_acc) = sampler.get("output").and_then(|v| v.as_u64()).map(|u| u as usize) else {
                continue;
            };
            let interp = match sampler
                .get("interpolation")
                .and_then(|v| v.as_str())
                .unwrap_or("LINEAR")
            {
                "STEP" => ImportedAnimInterp::Step,
                "CUBICSPLINE" => ImportedAnimInterp::CubicSpline,
                _ => ImportedAnimInterp::Linear,
            };
            let Ok(times_raw) = read_accessor_f32_vecs::<1>(buffers, buffer_views, accessors, in_acc) else {
                continue;
            };
            if times_raw.is_empty() {
                continue;
            }
            for t in &times_raw {
                if t[0].is_finite() {
                    max_time = max_time.max(t[0]);
                }
            }
            let is_cubic = interp == ImportedAnimInterp::CubicSpline;
            let track = tracks_by_bone.entry(bone_idx).or_insert_with(|| ImportedBoneTrack {
                bone_index: bone_idx,
                ..ImportedBoneTrack::default()
            });

            match path {
                "translation" => {
                    if let Ok(vals) = read_accessor_f32_vecs::<3>(buffers, buffer_views, accessors, out_acc) {
                        track.translation_interp = interp;
                        track.translation_keys.clear();
                        for (k, t) in times_raw.iter().enumerate() {
                            let val_idx = if is_cubic { k * 3 + 1 } else { k };
                            if let Some(v) = vals.get(val_idx) {
                                track.translation_keys.push((t[0], Vec3::from(*v)));
                            }
                        }
                    }
                }
                "rotation" => {
                    if let Ok(vals) = read_accessor_f32_vecs::<4>(buffers, buffer_views, accessors, out_acc) {
                        track.rotation_interp = interp;
                        track.rotation_keys.clear();
                        for (k, t) in times_raw.iter().enumerate() {
                            let val_idx = if is_cubic { k * 3 + 1 } else { k };
                            if let Some(q) = vals.get(val_idx) {
                                let qn = crate::codecs::safe_normalize_quat(Quat::from_xyzw(
                                    q[0], q[1], q[2], q[3],
                                ));
                                track.rotation_keys.push((t[0], qn));
                            }
                        }
                    }
                }
                "scale" => {
                    if let Ok(vals) = read_accessor_f32_vecs::<3>(buffers, buffer_views, accessors, out_acc) {
                        track.scale_interp = interp;
                        track.scale_keys.clear();
                        for (k, t) in times_raw.iter().enumerate() {
                            let val_idx = if is_cubic { k * 3 + 1 } else { k };
                            if let Some(v) = vals.get(val_idx) {
                                track.scale_keys.push((t[0], Vec3::from(*v)));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if !tracks_by_bone.is_empty() {
            let mut tracks: Vec<ImportedBoneTrack> = tracks_by_bone.into_values().collect();
            tracks.sort_by_key(|t| t.bone_index);
            clips.push(ImportedAnimClip {
                name: clip_name,
                duration: max_time.max(0.01),
                tracks,
            });
        }
    }
    clips
}

/// Encode an arbitrary `ExportedMeshBuffers` (e.g. Surface Nets watertight reconstruction) directly into `.glb`.
pub fn encode_mesh_buffers_to_glb(mesh: &ExportedMeshBuffers) -> Result<Vec<u8>, String> {
    if mesh.positions.is_empty() || mesh.indices.len() < 3 {
        return Err("Cannot encode empty mesh to GLB".to_string());
    }
    let mut bin: Vec<u8> = Vec::new();
    let pad4 = |buf: &mut Vec<u8>| {
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
    };
    let pos_off = 0usize;
    let pos_bytes: &[u8] = bytemuck::cast_slice(&mesh.positions);
    bin.extend_from_slice(pos_bytes);
    pad4(&mut bin);

    let nrm_off = bin.len();
    let nrm_bytes: &[u8] = bytemuck::cast_slice(&mesh.normals);
    bin.extend_from_slice(nrm_bytes);
    pad4(&mut bin);

    let col_off = bin.len();
    let col_bytes: &[u8] = bytemuck::cast_slice(&mesh.colors_rgba);
    bin.extend_from_slice(col_bytes);
    pad4(&mut bin);

    let idx_off = bin.len();
    let idx_bytes: &[u8] = bytemuck::cast_slice(&mesh.indices);
    bin.extend_from_slice(idx_bytes);
    pad4(&mut bin);

    let root = json!({
        "asset": { "version": "2.0", "generator": "SplaX Engine SurfaceNets GLB" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0, "name": "SplaXSurfaceMesh" }],
        "materials": [{
            "name": "SplaXVertexColorPBR",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.05,
                "roughnessFactor": 0.65
            }
        }],
        "meshes": [{
            "name": "SplaXSurfaceMesh",
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1, "COLOR_0": 2 },
                "indices": 3,
                "mode": 4,
                "material": 0
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_bytes.len(), "target": 34962 },
            { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_bytes.len(), "target": 34962 },
            { "buffer": 0, "byteOffset": col_off, "byteLength": col_bytes.len(), "target": 34962 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_bytes.len(), "target": 34963 }
        ],
        "accessors": [
            {
                "bufferView": 0, "componentType": 5126, "count": mesh.positions.len(), "type": "VEC3",
                "min": mesh.min_pos, "max": mesh.max_pos
            },
            { "bufferView": 1, "componentType": 5126, "count": mesh.normals.len(), "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": mesh.colors_rgba.len(), "type": "VEC4" },
            { "bufferView": 3, "componentType": 5125, "count": mesh.indices.len(), "type": "SCALAR" }
        ]
    });

    let mut json_bytes = serde_json::to_vec(&root).map_err(|e| format!("GLB JSON error: {e}"))?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION_2.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok(out)
}

/// Build glTF JSON + raw BIN payload for any of the 3 export modes.
fn build_gltf_json_and_bin(
    splats: &[SplatGpu],
    opts: &AssetExportOptions,
) -> Result<(Value, Vec<u8>), String> {
    let mut bin: Vec<u8> = Vec::new();
    let pad4 = |buf: &mut Vec<u8>| {
        while !buf.len().is_multiple_of(4) {
            buf.push(0);
        }
    };

    match opts.gltf_mode {
        GltfExportMode::TriangleMesh | GltfExportMode::SurfaceNetsMesh => {
            let mesh = if opts.gltf_mode == GltfExportMode::SurfaceNetsMesh {
                crate::mesh_ops::extract_surface_nets_from_splats(
                    splats,
                    crate::mesh_ops::SurfaceNetsConfig::default(),
                )
                .unwrap_or_else(|_| splats_to_export_mesh(splats, CoordSystem::SplaxYUp))
            } else {
                splats_to_export_mesh(splats, CoordSystem::SplaxYUp)
            };
            let pos_off = 0usize;
            let pos_bytes: &[u8] = bytemuck::cast_slice(&mesh.positions);
            bin.extend_from_slice(pos_bytes);
            pad4(&mut bin);

            let nrm_off = bin.len();
            let nrm_bytes: &[u8] = bytemuck::cast_slice(&mesh.normals);
            bin.extend_from_slice(nrm_bytes);
            pad4(&mut bin);

            let col_off = bin.len();
            let col_bytes: &[u8] = bytemuck::cast_slice(&mesh.colors_rgba);
            bin.extend_from_slice(col_bytes);
            pad4(&mut bin);

            let idx_off = bin.len();
            let idx_bytes: &[u8] = bytemuck::cast_slice(&mesh.indices);
            bin.extend_from_slice(idx_bytes);
            pad4(&mut bin);

            let root = json!({
                "asset": { "version": "2.0", "generator": "SplaX Engine" },
                "scene": 0,
                "scenes": [{ "nodes": [0] }],
                "nodes": [{ "mesh": 0, "name": "SplaXExport" }],
                "materials": [{
                    "name": "SplaXVertexColorPBR",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "metallicFactor": 0.05,
                        "roughnessFactor": 0.78
                    },
                    "doubleSided": true
                }],
                "meshes": [{
                    "name": "SplaXMesh",
                    "primitives": [{
                        "mode": 4,
                        "material": 0,
                        "indices": 3,
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "COLOR_0": 2
                        }
                    }]
                }],
                "buffers": [{ "byteLength": bin.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_bytes.len(), "target": 34962 },
                    { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_bytes.len(), "target": 34962 },
                    { "buffer": 0, "byteOffset": col_off, "byteLength": col_bytes.len(), "target": 34962 },
                    { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_bytes.len(), "target": 34963 }
                ],
                "accessors": [
                    {
                        "bufferView": 0, "componentType": 5126, "count": mesh.positions.len(), "type": "VEC3",
                        "min": mesh.min_pos, "max": mesh.max_pos
                    },
                    { "bufferView": 1, "componentType": 5126, "count": mesh.normals.len(), "type": "VEC3" },
                    { "bufferView": 2, "componentType": 5126, "count": mesh.colors_rgba.len(), "type": "VEC4" },
                    { "bufferView": 3, "componentType": 5125, "count": mesh.indices.len(), "type": "SCALAR" }
                ]
            });
            Ok((root, bin))
        }
        GltfExportMode::GaussianSplat => {
            let n = splats.len();
            let mut positions: Vec<[f32; 3]> = Vec::with_capacity(n);
            let mut colors: Vec<[f32; 4]> = Vec::with_capacity(n);
            let mut rotations: Vec<[f32; 4]> = Vec::with_capacity(n);
            let mut scales: Vec<[f32; 3]> = Vec::with_capacity(n);
            let mut opacities: Vec<f32> = Vec::with_capacity(n);
            let mut sh0: Vec<[f32; 3]> = Vec::with_capacity(n);
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);

            for s in splats {
                let (pos, sc, q, rgb, op) = splat_to_gaussian(s, CoordSystem::SplaxYUp);
                bmin = bmin.min(pos);
                bmax = bmax.max(pos);
                positions.push(pos.to_array());
                colors.push([
                    srgb_u8_to_linear(rgb[0]),
                    srgb_u8_to_linear(rgb[1]),
                    srgb_u8_to_linear(rgb[2]),
                    op,
                ]);
                rotations.push([q.x, q.y, q.z, q.w]);
                scales.push([sc.x.max(1e-5).ln(), sc.y.max(1e-5).ln(), sc.z.max(1e-5).ln()]);
                opacities.push(op);
                sh0.push([
                    (rgb[0] as f32 / 255.0 - 0.5) / SH_C0,
                    (rgb[1] as f32 / 255.0 - 0.5) / SH_C0,
                    (rgb[2] as f32 / 255.0 - 0.5) / SH_C0,
                ]);
            }

            let push_slice = |bin: &mut Vec<u8>, data: &[u8]| -> (usize, usize) {
                let off = bin.len();
                bin.extend_from_slice(data);
                while !bin.len().is_multiple_of(4) {
                    bin.push(0);
                }
                (off, data.len())
            };

            let (p_off, p_len) = push_slice(&mut bin, bytemuck::cast_slice(&positions));
            let (c_off, c_len) = push_slice(&mut bin, bytemuck::cast_slice(&colors));
            let (r_off, r_len) = push_slice(&mut bin, bytemuck::cast_slice(&rotations));
            let (s_off, s_len) = push_slice(&mut bin, bytemuck::cast_slice(&scales));
            let (o_off, o_len) = push_slice(&mut bin, bytemuck::cast_slice(&opacities));
            let (sh_off, sh_len) = push_slice(&mut bin, bytemuck::cast_slice(&sh0));

            let root = json!({
                "asset": { "version": "2.0", "generator": "SplaX Engine" },
                "extensionsUsed": ["KHR_gaussian_splatting"],
                "scene": 0,
                "scenes": [{ "nodes": [0] }],
                "nodes": [{ "mesh": 0, "name": "SplaXGaussianSplats" }],
                "meshes": [{
                    "name": "GaussianSplatField",
                    "primitives": [{
                        "mode": 0,
                        "attributes": {
                            "POSITION": 0,
                            "COLOR_0": 1,
                            "KHR_gaussian_splatting:ROTATION": 2,
                            "KHR_gaussian_splatting:SCALE": 3,
                            "KHR_gaussian_splatting:OPACITY": 4,
                            "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0": 5
                        },
                        "extensions": {
                            "KHR_gaussian_splatting": {
                                "kernel": "ellipse",
                                "colorSpace": "srgb_rec709_display",
                                "sortingMethod": "cameraDistance",
                                "projection": "perspective"
                            }
                        }
                    }]
                }],
                "buffers": [{ "byteLength": bin.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": p_off, "byteLength": p_len, "target": 34962 },
                    { "buffer": 0, "byteOffset": c_off, "byteLength": c_len, "target": 34962 },
                    { "buffer": 0, "byteOffset": r_off, "byteLength": r_len, "target": 34962 },
                    { "buffer": 0, "byteOffset": s_off, "byteLength": s_len, "target": 34962 },
                    { "buffer": 0, "byteOffset": o_off, "byteLength": o_len, "target": 34962 },
                    { "buffer": 0, "byteOffset": sh_off, "byteLength": sh_len, "target": 34962 }
                ],
                "accessors": [
                    {
                        "bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3",
                        "min": if bmin.is_finite() { bmin.to_array() } else { [0.0; 3] },
                        "max": if bmax.is_finite() { bmax.to_array() } else { [0.0; 3] }
                    },
                    { "bufferView": 1, "componentType": 5126, "count": n, "type": "VEC4" },
                    { "bufferView": 2, "componentType": 5126, "count": n, "type": "VEC4" },
                    { "bufferView": 3, "componentType": 5126, "count": n, "type": "VEC3" },
                    { "bufferView": 4, "componentType": 5126, "count": n, "type": "SCALAR" },
                    { "bufferView": 5, "componentType": 5126, "count": n, "type": "VEC3" }
                ]
            });
            Ok((root, bin))
        }
        GltfExportMode::GaussianSplatSpz => {
            // Embed compressed Niantic SPZ v3 stream directly inside GLB BIN bufferView!
            let spz_bytes = encode_spz(
                splats,
                opts.spz_version.clamp(2, 3),
                opts.spz_fractional_bits,
                CoordSystem::SplaxYUp,
                opts.morton_sort,
            )?;
            let spz_len = spz_bytes.len();
            bin.extend_from_slice(&spz_bytes);
            pad4(&mut bin);

            let (bmin, bmax) = engine_splat::types::compute_bounds(splats);
            let root = json!({
                "asset": { "version": "2.0", "generator": "SplaX Engine" },
                "extensionsUsed": [
                    "KHR_gaussian_splatting",
                    "KHR_gaussian_splatting_compression_spz"
                ],
                "extensionsRequired": [
                    "KHR_gaussian_splatting_compression_spz"
                ],
                "scene": 0,
                "scenes": [{ "nodes": [0] }],
                "nodes": [{ "mesh": 0, "name": "SplaXSpzSplats" }],
                "meshes": [{
                    "name": "GaussianSplatSpzField",
                    "primitives": [{
                        "mode": 0,
                        "attributes": {},
                        "extensions": {
                            "KHR_gaussian_splatting": {
                                "kernel": "ellipse",
                                "colorSpace": "srgb_rec709_display",
                                "extensions": {
                                    "KHR_gaussian_splatting_compression_spz": {
                                        "bufferView": 0,
                                        "boundsMin": bmin.to_array(),
                                        "boundsMax": bmax.to_array(),
                                        "count": splats.len()
                                    }
                                }
                            },
                            "KHR_gaussian_splatting_compression_spz": {
                                "bufferView": 0
                            }
                        }
                    }]
                }],
                "buffers": [{ "byteLength": bin.len() }],
                "bufferViews": [
                    { "buffer": 0, "byteOffset": 0, "byteLength": spz_len }
                ]
            });
            Ok((root, bin))
        }
    }
}

/// Encode `splats` as a single self-contained binary `.glb` file (glTF 2.0).
pub fn encode_glb(splats: &[SplatGpu], opts: &AssetExportOptions) -> Result<Vec<u8>, String> {
    let (root, bin) = build_gltf_json_and_bin(splats, opts)?;
    let mut json_bytes =
        serde_json::to_vec(&root).map_err(|e| format!("Failed to serialize GLB JSON: {e}"))?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let mut bin_padded = bin;
    while !bin_padded.len().is_multiple_of(4) {
        bin_padded.push(0);
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin_padded.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION_2.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());

    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);

    out.extend_from_slice(&(bin_padded.len() as u32).to_le_bytes());
    out.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin_padded);

    Ok(out)
}

/// Encode `splats` as a self-contained JSON `.gltf` with base64-embedded data URI buffer.
pub fn encode_gltf_embedded(
    splats: &[SplatGpu],
    opts: &AssetExportOptions,
) -> Result<Vec<u8>, String> {
    let (mut root, bin) = build_gltf_json_and_bin(splats, opts)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bin);
    let data_uri = format!("data:application/octet-stream;base64,{b64}");
    if let Some(buf0) = root
        .get_mut("buffers")
        .and_then(|v| v.as_array_mut())
        .and_then(|a| a.first_mut())
        .and_then(|o| o.as_object_mut())
    {
        buf0.insert("uri".to_string(), Value::String(data_uri));
    }
    serde_json::to_vec_pretty(&root).map_err(|e| format!("Failed to serialize .gltf JSON: {e}"))
}
