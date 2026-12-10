//! Pure-Rust Binary & ASCII `.stl` (Stereolithography) triangle mesh bidirectional codec.
//! Supports automatic Binary vs ASCII detection, vertex-normal smoothing/creases via `mesh_to_splats`,
//! and universal Binary STL export from `SplatGpu` slices.

use crate::codecs::mesh_to_splats::{
    MeshPrimitive, bake_mesh_primitives_to_splats, splats_to_export_mesh,
};
use crate::codecs::{AssetImportOptions, CoordSystem, convert_pos};
use engine_splat::types::{SplatGpu, WorldBuffer};
use glam::Vec3;

const MAX_STL_TRIANGLES: usize = 5_000_000;

/// Detect whether an STL byte buffer is ASCII STL vs Binary STL.
/// Note: Some CAD tools write binary STL headers that start with `"solid "`!
/// Therefore we verify exact binary size (`84 + tri_count * 50`) before assuming ASCII.
fn is_ascii_stl(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return true;
    }
    let tri_count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
    let expected_bin = 84usize.saturating_add(tri_count.saturating_mul(50));
    if tri_count > 0 && expected_bin == bytes.len() {
        return false;
    }
    let prefix = std::str::from_utf8(&bytes[..bytes.len().min(256)]).unwrap_or("");
    let trimmed = prefix.trim_start();
    trimmed.starts_with("solid") && (trimmed.contains("facet") || std::str::from_utf8(bytes).is_ok())
}

/// Decode a Binary or ASCII `.stl` mesh into a `WorldBuffer` of surface splats.
pub fn decode_stl(
    name: impl Into<String>,
    bytes: &[u8],
    opts: &AssetImportOptions,
) -> Result<WorldBuffer, String> {
    if bytes.is_empty() {
        return Err("STL file is empty".to_string());
    }
    let coord = opts.coord_system.resolve_for(crate::codecs::AssetFormat::Stl);
    let prim = if is_ascii_stl(bytes) {
        parse_ascii_stl(bytes, coord)?
    } else {
        parse_binary_stl(bytes, coord)?
    };
    bake_mesh_primitives_to_splats(name, &[prim], opts)
}

fn parse_binary_stl(bytes: &[u8], coord: CoordSystem) -> Result<MeshPrimitive, String> {
    if bytes.len() < 84 {
        return Err(format!("Binary STL truncated header ({} bytes)", bytes.len()));
    }
    let tri_count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
    if tri_count == 0 {
        return Err("Binary STL contains 0 triangles".to_string());
    }
    if tri_count > MAX_STL_TRIANGLES {
        return Err(format!(
            "Binary STL triangle count {tri_count} exceeds safety cap {MAX_STL_TRIANGLES}"
        ));
    }
    let needed = 84usize
        .checked_add(tri_count.checked_mul(50).ok_or("STL size overflow")?)
        .ok_or("STL size overflow")?;
    if bytes.len() < needed {
        return Err(format!(
            "Binary STL truncated: need {needed} bytes for {tri_count} triangles, got {}",
            bytes.len()
        ));
    }

    // Check optional Magics/VisCAM color header (`COLOR=` in first 80 bytes).
    let header_str = std::str::from_utf8(&bytes[..80]).unwrap_or("");
    let has_materialise_color = header_str.contains("COLOR=");

    let mut prim = MeshPrimitive {
        positions: Vec::with_capacity(tri_count * 3),
        normals: Vec::with_capacity(tri_count * 3),
        colors: Vec::new(),
        indices: Vec::with_capacity(tri_count * 3),
        base_color: [0.76, 0.78, 0.82, 1.0],
        metallic_factor: 0.0,
        roughness_factor: 0.55,
        ..MeshPrimitive::default()
    };

    let read_vec3 = |slice: &[u8]| -> Vec3 {
        let x = f32::from_le_bytes(slice[0..4].try_into().unwrap());
        let y = f32::from_le_bytes(slice[4..8].try_into().unwrap());
        let z = f32::from_le_bytes(slice[8..12].try_into().unwrap());
        convert_pos(Vec3::new(x, y, z), coord)
    };

    let mut any_attr_color = false;
    let mut tri_colors: Vec<[f32; 4]> = Vec::new();
    if has_materialise_color {
        tri_colors.reserve(tri_count * 3);
    }

    for t in 0..tri_count {
        let off = 84 + t * 50;
        let rec = &bytes[off..off + 50];
        let mut n = read_vec3(&rec[0..12]).normalize_or_zero();
        let v0 = read_vec3(&rec[12..24]);
        let v1 = read_vec3(&rec[24..36]);
        let v2 = read_vec3(&rec[36..48]);
        let attr = u16::from_le_bytes(rec[48..50].try_into().unwrap());

        if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
            continue;
        }
        if n.length_squared() < 1e-4 {
            let fnrm = (v1 - v0).cross(v2 - v0).normalize_or_zero();
            n = if fnrm.length_squared() > 1e-4 { fnrm } else { Vec3::Y };
        }

        let base = prim.positions.len() as u32;
        prim.positions.push(v0);
        prim.positions.push(v1);
        prim.positions.push(v2);
        prim.normals.push(n);
        prim.normals.push(n);
        prim.normals.push(n);
        prim.indices.push(base);
        prim.indices.push(base + 1);
        prim.indices.push(base + 2);

        if has_materialise_color {
            // VisCAM/SolidView 15-bit RGB (bit 15 valid flag, 5-bit channels)
            let c = if (attr & 0x8000) != 0 {
                any_attr_color = true;
                let r = ((attr & 0x1F) as f32) / 31.0;
                let g = (((attr >> 5) & 0x1F) as f32) / 31.0;
                let b = (((attr >> 10) & 0x1F) as f32) / 31.0;
                [
                    crate::codecs::mesh_to_splats::srgb_f32_to_linear(r),
                    crate::codecs::mesh_to_splats::srgb_f32_to_linear(g),
                    crate::codecs::mesh_to_splats::srgb_f32_to_linear(b),
                    1.0,
                ]
            } else {
                [1.0, 1.0, 1.0, 1.0]
            };
            tri_colors.push(c);
            tri_colors.push(c);
            tri_colors.push(c);
        }
    }

    if any_attr_color && tri_colors.len() == prim.positions.len() {
        prim.colors = tri_colors;
        prim.base_color = [1.0, 1.0, 1.0, 1.0];
    }

    if prim.indices.is_empty() {
        return Err("Binary STL contained zero valid triangles".to_string());
    }
    Ok(prim)
}

fn parse_ascii_stl(bytes: &[u8], coord: CoordSystem) -> Result<MeshPrimitive, String> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| format!("Invalid UTF-8 in ASCII STL: {e}"))?;
    let mut prim = MeshPrimitive {
        base_color: [0.76, 0.78, 0.82, 1.0],
        metallic_factor: 0.0,
        roughness_factor: 0.55,
        ..MeshPrimitive::default()
    };
    let mut cur_normal = Vec3::ZERO;
    let mut verts: Vec<Vec3> = Vec::with_capacity(4);

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        if tag.eq_ignore_ascii_case("facet") {
            verts.clear();
            cur_normal = Vec3::ZERO;
            if let Some(sub) = parts.next() {
                if sub.eq_ignore_ascii_case("normal") {
                    let nums: Vec<f32> = parts.filter_map(|t| t.parse::<f32>().ok()).collect();
                    if nums.len() >= 3 {
                        cur_normal = convert_pos(Vec3::new(nums[0], nums[1], nums[2]), coord)
                            .normalize_or_zero();
                    }
                }
            }
        } else if tag.eq_ignore_ascii_case("vertex") {
            let nums: Vec<f32> = parts.filter_map(|t| t.parse::<f32>().ok()).collect();
            if nums.len() >= 3 {
                verts.push(convert_pos(Vec3::new(nums[0], nums[1], nums[2]), coord));
            }
        } else if tag.eq_ignore_ascii_case("endfacet") {
            if verts.len() >= 3 {
                if prim.indices.len() / 3 >= MAX_STL_TRIANGLES {
                    break;
                }
                for k in 1..(verts.len() - 1) {
                    let v0 = verts[0];
                    let v1 = verts[k];
                    let v2 = verts[k + 1];
                    if !v0.is_finite() || !v1.is_finite() || !v2.is_finite() {
                        continue;
                    }
                    let n = if cur_normal.length_squared() > 1e-4 {
                        cur_normal
                    } else {
                        let fnrm = (v1 - v0).cross(v2 - v0).normalize_or_zero();
                        if fnrm.length_squared() > 1e-4 { fnrm } else { Vec3::Y }
                    };
                    let base = prim.positions.len() as u32;
                    prim.positions.push(v0);
                    prim.positions.push(v1);
                    prim.positions.push(v2);
                    prim.normals.push(n);
                    prim.normals.push(n);
                    prim.normals.push(n);
                    prim.indices.push(base);
                    prim.indices.push(base + 1);
                    prim.indices.push(base + 2);
                }
            }
            verts.clear();
        }
    }

    if prim.indices.is_empty() {
        return Err("ASCII STL contained zero valid facets".to_string());
    }
    Ok(prim)
}

/// Encode a `SplatGpu` slice into a universal Binary `.stl` triangle mesh buffer.
pub fn encode_stl(splats: &[SplatGpu], coord: CoordSystem) -> Vec<u8> {
    let mesh = splats_to_export_mesh(splats, coord);
    encode_mesh_buffers_to_stl(&mesh)
}

/// Encode an `ExportedMeshBuffers` directly into Binary `.stl` bytes.
pub fn encode_mesh_buffers_to_stl(
    mesh: &crate::codecs::mesh_to_splats::ExportedMeshBuffers,
) -> Vec<u8> {
    let tri_count = mesh.indices.len() / 3;
    let mut out = Vec::with_capacity(84 + tri_count * 50);
    let mut header = [0u8; 80];
    let banner = b"Binary STL generated by SplaX Engine";
    header[..banner.len()].copy_from_slice(banner);
    out.extend_from_slice(&header);
    out.extend_from_slice(&(tri_count as u32).to_le_bytes());

    for t in 0..tri_count {
        let i0 = mesh.indices[t * 3] as usize;
        let i1 = mesh.indices[t * 3 + 1] as usize;
        let i2 = mesh.indices[t * 3 + 2] as usize;
        let p0 = Vec3::from(mesh.positions[i0]);
        let p1 = Vec3::from(mesh.positions[i1]);
        let p2 = Vec3::from(mesh.positions[i2]);
        let n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        for v in [n, p0, p1, p2] {
            out.extend_from_slice(&v.x.to_le_bytes());
            out.extend_from_slice(&v.y.to_le_bytes());
            out.extend_from_slice(&v.z.to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}
