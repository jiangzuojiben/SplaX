use crate::splat::baker::bake_scene_script;
use crate::splat::scene_script::SceneScript;
use crate::splat::types::{
    AnimMode, FootprintShape, SplatGpu, WorldBuffer, covariance_from_quat_scale,
};
use glam::{Mat3, Quat, Vec3};
use std::collections::HashMap;
use std::path::Path;

/// Load any supported scene or Gaussian splat asset by extension:
/// - `.ron` / `.json`: Declarative SDF SceneScript (also supports hot-reload)
/// - `.splat`: Standard 32-byte-per-splat 3DGS binary format
/// - `.ply`: Standard binary_little_endian 3DGS PLY format
/// - `.bin` / `.f32` / `.ink`: Raw 16-float (64-byte) Ink Studio compatible world buffer
pub fn load_asset_from_path(
    path: &Path,
    bake_res_override: Option<f32>,
) -> Result<(WorldBuffer, Option<SceneScript>), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "ron" | "json" => {
            let script = SceneScript::load_from_path(path)?;
            let mut world = bake_scene_script(&script, bake_res_override);
            world.source_path = Some(path.to_path_buf());
            Ok((world, Some(script)))
        }
        "splat" => {
            let mut world = load_dot_splat(path)?;
            world.source_path = Some(path.to_path_buf());
            Ok((world, None))
        }
        "ply" => {
            let mut world = load_3dgs_ply(path)?;
            world.source_path = Some(path.to_path_buf());
            Ok((world, None))
        }
        "bin" | "f32" | "ink" => {
            let mut world = load_ink_raw_buffer(path)?;
            world.source_path = Some(path.to_path_buf());
            Ok((world, None))
        }
        _ => Err(format!(
            "Unsupported file extension '.{ext}'. Supported: .ron, .json, .splat, .ply, .bin"
        )),
    }
}

/// Parse standard 32-byte-per-splat `.splat` binary format:
/// [pos: 3xf32 (12B), scale: 3xf32 (12B), rgba: 4xu8 (4B), rot: 4xu8 (4B)].
pub fn parse_dot_splat_bytes(name: impl Into<String>, bytes: &[u8]) -> Result<WorldBuffer, String> {
    const STRIDE: usize = 32;
    if bytes.len() < STRIDE || bytes.len() % STRIDE != 0 {
        return Err(format!(
            "Invalid .splat size {} bytes (must be a non-zero multiple of 32)",
            bytes.len()
        ));
    }

    let count = bytes.len() / STRIDE;
    let mut splats = Vec::with_capacity(count);

    for i in 0..count {
        let base = i * STRIDE;
        let f = |off: usize| -> f32 {
            f32::from_le_bytes(bytes[base + off..base + off + 4].try_into().unwrap())
        };
        let pos = Vec3::new(f(0), -f(4), -f(8)); // Flip standard COLMAP Y-down to Y-up
        let scale = Vec3::new(f(12).abs(), f(16).abs(), f(20).abs()).clamp(Vec3::splat(1e-4), Vec3::splat(10.0));
        let rgb = [bytes[base + 24], bytes[base + 25], bytes[base + 26]];
        let alpha = bytes[base + 27] as f32 / 255.0;

        let qw = (bytes[base + 28] as f32 - 128.0) / 128.0;
        let qx = (bytes[base + 29] as f32 - 128.0) / 128.0;
        let qy = -(bytes[base + 30] as f32 - 128.0) / 128.0;
        let qz = -(bytes[base + 31] as f32 - 128.0) / 128.0;
        let quat = Quat::from_xyzw(qx, qy, qz, qw).normalize();

        let cov = covariance_from_quat_scale(quat, scale);
        let normal = shortest_axis_normal(quat, scale);

        splats.push(SplatGpu::new(
            pos,
            alpha.clamp(0.02, 1.0),
            cov,
            rgb,
            0,
            1,
            FootprintShape::SoftGaussian,
            (i & 0xFF) as u8,
            normal,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        ));
    }

    Ok(WorldBuffer::from_splats(name, splats))
}

pub fn load_dot_splat(path: &Path) -> Result<WorldBuffer, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read .splat: {e}"))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported .splat");
    parse_dot_splat_bytes(name, &bytes)
}

/// Parse raw Ink Studio 16-float (64-byte) `Float32Array` world buffer.
pub fn parse_ink_raw_bytes(name: impl Into<String>, bytes: &[u8]) -> Result<WorldBuffer, String> {
    const STRIDE: usize = 64;
    if bytes.len() < STRIDE || bytes.len() % STRIDE != 0 {
        return Err(format!(
            "Invalid raw 16-float buffer size {} bytes (must be a non-zero multiple of 64)",
            bytes.len()
        ));
    }
    let count = bytes.len() / STRIDE;
    let mut splats = Vec::with_capacity(count);
    for i in 0..count {
        let chunk = &bytes[i * STRIDE..(i + 1) * STRIDE];
        let mut floats = [0.0f32; 16];
        for (j, slot) in floats.iter_mut().enumerate() {
            *slot = f32::from_le_bytes(chunk[j * 4..(j + 1) * 4].try_into().unwrap());
        }
        splats.push(SplatGpu {
            pos_density: [floats[0], floats[1], floats[2], floats[3]],
            cov0_color: [floats[4], floats[5], floats[6], floats[7]],
            cov1_kind: [floats[8], floats[9], floats[10], floats[11]],
            anim_extra: [floats[12], floats[13], floats[14], floats[15]],
        });
    }
    Ok(WorldBuffer::from_splats(name, splats))
}

pub fn load_ink_raw_buffer(path: &Path) -> Result<WorldBuffer, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read raw buffer: {e}"))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Ink Raw Buffer");
    parse_ink_raw_bytes(name, &bytes)
}

/// Parse standard binary_little_endian 3D Gaussian Splatting `.ply` files.
pub fn load_3dgs_ply(path: &Path) -> Result<WorldBuffer, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read .ply: {e}"))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported .ply");
    parse_3dgs_ply_bytes(name, &bytes)
}

pub fn parse_3dgs_ply_bytes(name: impl Into<String>, bytes: &[u8]) -> Result<WorldBuffer, String> {
    let marker = b"end_header\n";
    let (header_end, data_start) = if let Some(pos) = bytes.windows(marker.len()).position(|w| w == marker) {
        (pos, pos + marker.len())
    } else {
        let marker_crlf = b"end_header\r\n";
        let pos = bytes
            .windows(marker_crlf.len())
            .position(|w| w == marker_crlf)
            .ok_or_else(|| "Invalid PLY: missing end_header".to_string())?;
        (pos, pos + marker_crlf.len())
    };

    let header = std::str::from_utf8(&bytes[..header_end])
        .map_err(|e| format!("Invalid UTF-8 PLY header: {e}"))?;

    let mut is_binary_le = false;
    let mut vertex_count = 0usize;
    let mut in_vertex = false;
    let mut prop_offsets: HashMap<String, (usize, usize)> = HashMap::new();
    let mut stride = 0usize;

    for line in header.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "format" if parts.len() >= 2 => {
                is_binary_le = parts[1] == "binary_little_endian";
            }
            "element" if parts.len() >= 3 => {
                in_vertex = parts[1] == "vertex";
                if in_vertex {
                    vertex_count = parts[2]
                        .parse::<usize>()
                        .map_err(|e| format!("Bad vertex count: {e}"))?;
                }
            }
            "property" if in_vertex && parts.len() >= 3 => {
                let size = match parts[1] {
                    "float" | "float32" | "int" | "int32" | "uint" | "uint32" => 4,
                    "double" | "float64" => 8,
                    "short" | "int16" | "ushort" | "uint16" => 2,
                    "uchar" | "uint8" | "char" | "int8" => 1,
                    other => return Err(format!("Unsupported PLY property type '{other}'")),
                };
                prop_offsets.insert(parts[2].to_string(), (stride, size));
                stride += size;
            }
            _ => {}
        }
    }

    if !is_binary_le {
        return Err("Only binary_little_endian 3DGS .ply files are supported".to_string());
    }
    if vertex_count == 0 || stride == 0 {
        return Err("PLY contains zero vertices".to_string());
    }
    let payload = &bytes[data_start..];
    if payload.len() < vertex_count * stride {
        return Err("PLY binary payload is truncated".to_string());
    }

    let get_off = |key: &str| -> Option<usize> {
        prop_offsets.get(key).and_then(|&(off, sz)| if sz == 4 { Some(off) } else { None })
    };

    let ox = get_off("x").ok_or("PLY missing property 'x'")?;
    let oy = get_off("y").ok_or("PLY missing property 'y'")?;
    let oz = get_off("z").ok_or("PLY missing property 'z'")?;

    let o_dc0 = get_off("f_dc_0");
    let o_dc1 = get_off("f_dc_1");
    let o_dc2 = get_off("f_dc_2");
    let o_r = prop_offsets.get("red").copied();
    let o_g = prop_offsets.get("green").copied();
    let o_b = prop_offsets.get("blue").copied();

    let o_op = get_off("opacity");
    let o_s0 = get_off("scale_0");
    let o_s1 = get_off("scale_1");
    let o_s2 = get_off("scale_2");
    let o_r0 = get_off("rot_0");
    let o_r1 = get_off("rot_1");
    let o_r2 = get_off("rot_2");
    let o_r3 = get_off("rot_3");

    const SH_C0: f32 = 0.28209479177387814;
    let mut splats = Vec::with_capacity(vertex_count);

    for i in 0..vertex_count {
        let base = i * stride;
        let read_f32 = |off: usize| -> f32 {
            f32::from_le_bytes(payload[base + off..base + off + 4].try_into().unwrap())
        };

        let pos = Vec3::new(read_f32(ox), -read_f32(oy), -read_f32(oz));
        let rgb = if let (Some(d0), Some(d1), Some(d2)) = (o_dc0, o_dc1, o_dc2) {
            let r = (0.5 + SH_C0 * read_f32(d0)).clamp(0.0, 1.0);
            let g = (0.5 + SH_C0 * read_f32(d1)).clamp(0.0, 1.0);
            let b = (0.5 + SH_C0 * read_f32(d2)).clamp(0.0, 1.0);
            [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
        } else if let (Some((ir, 1)), Some((ig, 1)), Some((ib, 1))) = (o_r, o_g, o_b) {
            [payload[base + ir], payload[base + ig], payload[base + ib]]
        } else {
            [200, 200, 200]
        };

        let opacity = if let Some(op) = o_op {
            let v = read_f32(op);
            1.0 / (1.0 + (-v).exp())
        } else {
            0.95
        };

        let scale = if let (Some(s0), Some(s1), Some(s2)) = (o_s0, o_s1, o_s2) {
            Vec3::new(read_f32(s0).exp(), read_f32(s1).exp(), read_f32(s2).exp())
                .clamp(Vec3::splat(1e-4), Vec3::splat(10.0))
        } else {
            Vec3::splat(0.05)
        };

        let quat = if let (Some(r0), Some(r1), Some(r2), Some(r3)) = (o_r0, o_r1, o_r2, o_r3) {
            Quat::from_xyzw(read_f32(r1), -read_f32(r2), -read_f32(r3), read_f32(r0)).normalize()
        } else {
            Quat::IDENTITY
        };

        let cov = covariance_from_quat_scale(quat, scale);
        let normal = shortest_axis_normal(quat, scale);

        splats.push(SplatGpu::new(
            pos,
            opacity.clamp(0.02, 1.0),
            cov,
            rgb,
            0,
            1,
            FootprintShape::SoftGaussian,
            (i & 0xFF) as u8,
            normal,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        ));
    }

    Ok(WorldBuffer::from_splats(name, splats))
}

fn shortest_axis_normal(quat: Quat, scale: Vec3) -> Vec3 {
    let m = Mat3::from_quat(quat);
    if scale.x <= scale.y && scale.x <= scale.z {
        m.x_axis.normalize_or_zero()
    } else if scale.y <= scale.z {
        m.y_axis.normalize_or_zero()
    } else {
        m.z_axis.normalize_or_zero()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::splat::types::unpack_rgb_ramp;

    #[test]
    fn dot_splat_parser_roundtrip() {
        let mut bytes = vec![0u8; 32];
        bytes[0..4].copy_from_slice(&1.5f32.to_le_bytes());
        bytes[4..8].copy_from_slice(&(-2.0f32).to_le_bytes());
        bytes[8..12].copy_from_slice(&(-0.5f32).to_le_bytes());
        bytes[12..16].copy_from_slice(&0.1f32.to_le_bytes());
        bytes[16..20].copy_from_slice(&0.1f32.to_le_bytes());
        bytes[20..24].copy_from_slice(&0.02f32.to_le_bytes());
        bytes[24..28].copy_from_slice(&[255, 128, 64, 255]);
        bytes[28..32].copy_from_slice(&[255, 128, 128, 128]);

        let wb = parse_dot_splat_bytes("test", &bytes).unwrap();
        assert_eq!(wb.splats.len(), 1);
        let s = wb.splats[0];
        assert!((s.pos_density[0] - 1.5).abs() < 1e-5);
        assert!((s.pos_density[1] - 2.0).abs() < 1e-5);
        let (rgb, _) = unpack_rgb_ramp(s.cov0_color[3]);
        assert_eq!(rgb, [255, 128, 64]);
    }

    #[test]
    fn ply_parser_reads_single_gaussian() {
        let header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n\
property float x\nproperty float y\nproperty float z\n\
property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n\
property float opacity\n\
property float scale_0\nproperty float scale_1\nproperty float scale_2\n\
property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n\
end_header\n";
        let mut buf = header.as_bytes().to_vec();
        let vals: [f32; 14] = [
            1.0, -2.0, -3.0, 0.0, 0.0, 0.0, 2.0, -2.3, -2.3, -3.5, 1.0, 0.0, 0.0, 0.0,
        ];
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let wb = parse_3dgs_ply_bytes("test.ply", &buf).unwrap();
        assert_eq!(wb.splats.len(), 1);
        assert!((wb.splats[0].pos_density[1] - 2.0).abs() < 1e-5);
    }
}
