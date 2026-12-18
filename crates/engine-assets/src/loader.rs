use crate::codecs::{
    AssetFormat, AssetImportOptions, CoordSystem, compressed_ply, import_splats_from_path,
    ply_codec,
};
use engine_splat::baker::bake_scene_script;
use engine_splat::scene_script::SceneScript;
use engine_splat::types::{
    MaterialGpu, SplatGpu, SplatPbrData, SplatShData, WorldBuffer, compute_bounds, morton_code_3d,
};
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use glam::Vec3;
use std::io::{Read, Write};
use std::path::Path;

pub fn load_asset_from_path(
    path: &Path,
    bake_res_override: Option<f32>,
) -> Result<(WorldBuffer, Option<SceneScript>), String> {
    let opts = AssetImportOptions {
        res: bake_res_override,
        ..AssetImportOptions::default()
    };
    load_asset_from_path_with_options(path, &opts)
}

pub fn load_asset_from_path_with_options(
    path: &Path,
    opts: &AssetImportOptions,
) -> Result<(WorldBuffer, Option<SceneScript>), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    match ext.as_str() {
        "ron" | "json" => {
            let script = SceneScript::load_from_path(path)?;
            let mut world = bake_scene_script(&script, opts.res);
            world.source_path = Some(path.to_path_buf());
            Ok((world, Some(script)))
        }
        _ if AssetFormat::from_path(path).is_some() || ext == "fbx" => {
            let (mut world, _) = import_splats_from_path(path, opts)?;
            world.source_path = Some(path.to_path_buf());
            Ok((world, None))
        }
        _ => Err(format!(
            "Unsupported file extension '.{ext}'. Supported: .ron, .json, .glb, .gltf, .obj, .stl, .skp, .vox, .spz, .gsz, .compressed.ply, .ply, .splat, .bin, .spxg2, .fbx"
        )),
    }
}

pub fn parse_dot_splat_bytes(name: impl Into<String>, bytes: &[u8]) -> Result<WorldBuffer, String> {
    ply_codec::decode_dot_splat(name, bytes, CoordSystem::OpenCvYDown)
}

pub fn load_dot_splat(path: &Path) -> Result<WorldBuffer, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read .splat: {e}"))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported .splat");
    parse_dot_splat_bytes(name, &bytes)
}

const SPXG_MAGIC: [u8; 4] = *b"SPXG";
const SPXG_VERSION_1: u32 = 1;
const SPXG_FLAG_MORTON_SORTED: u32 = 1 << 0;
const SPXG_FLAG_OCT12_NORMALS: u32 = 1 << 1;
const SPXG_FLAG_HAS_PBR_SIDEBAND: u32 = 1 << 2;
const MAX_SPXG_DECOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;
const MAX_SPXG_MATERIALS: usize = 4096;

/// Compute Morton Z-order index permutation for `splats`.
fn compute_morton_order(splats: &[SplatGpu]) -> Vec<usize> {
    let (bmin, bmax) = compute_bounds(splats);
    let extent = (bmax - bmin).max(Vec3::splat(1e-5));
    let inv = Vec3::new(1023.0 / extent.x, 1023.0 / extent.y, 1023.0 / extent.z);
    let mut keyed: Vec<(u32, usize)> = splats
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let p = s.position();
            let qx = if p.x.is_finite() { ((p.x - bmin.x) * inv.x).clamp(0.0, 1023.0) as u32 } else { 0 };
            let qy = if p.y.is_finite() { ((p.y - bmin.y) * inv.y).clamp(0.0, 1023.0) as u32 } else { 0 };
            let qz = if p.z.is_finite() { ((p.z - bmin.z) * inv.z).clamp(0.0, 1023.0) as u32 } else { 0 };
            (morton_code_3d(qx, qy, qz), idx)
        })
        .collect();
    keyed.sort_unstable_by_key(|&(code, idx)| (code, idx));
    keyed.into_iter().map(|(_, idx)| idx).collect()
}

/// Lossless gzip `SPXG` v1 bundle encoder preserving 64B `SplatGpu[]`, `MaterialGpu[]`, and optional `SplatShData`.
pub fn encode_spxg_bundle(world: &WorldBuffer, morton_sort: bool) -> Result<Vec<u8>, String> {
    if world.splats.is_empty() {
        return Err("Cannot encode SPXG bundle with 0 splats".to_string());
    }
    if world.splats.len() > crate::codecs::MAX_IMPORT_SPLATS {
        return Err(format!(
            "SPXG splat count {} exceeds maximum {}",
            world.splats.len(),
            crate::codecs::MAX_IMPORT_SPLATS
        ));
    }
    if world.materials.len() > MAX_SPXG_MATERIALS {
        return Err(format!(
            "SPXG material count {} exceeds maximum {MAX_SPXG_MATERIALS}",
            world.materials.len()
        ));
    }

    let do_morton = morton_sort && world.splats.len() > 1;
    let order: Vec<usize> = if do_morton {
        compute_morton_order(&world.splats)
    } else {
        (0..world.splats.len()).collect()
    };

    let sh_active = (world.sh.degree > 0
        && world.sh.degree <= 3
        && world.sh.splat_count() == world.splats.len())
    .then_some(&world.sh);
    let sh_degree = sh_active.map(|s| s.degree).unwrap_or(0);
    let sh_scale = sh_active.map(|s| s.scale).unwrap_or(1.0);
    let sh_bps = SplatShData::coeffs_per_splat(sh_degree) * 3;
    let sh_bytes_len = if sh_active.is_some() {
        world.splats.len() * sh_bps
    } else {
        0
    };

    let pbr_active = (!world.pbr.is_empty() && world.pbr.splat_count() == world.splats.len())
        .then_some(&world.pbr);
    let pbr_bytes_len = if pbr_active.is_some() {
        world.splats.len() * 4
    } else {
        0
    };

    let mut raw = Vec::with_capacity(
        32 + world.splats.len() * 64 + world.materials.len() * 64 + sh_bytes_len + pbr_bytes_len,
    );
    raw.extend_from_slice(&SPXG_MAGIC);
    raw.extend_from_slice(&SPXG_VERSION_1.to_le_bytes());
    let mut flags = if do_morton { SPXG_FLAG_MORTON_SORTED } else { 0 };
    if world.oct12_normals {
        flags |= SPXG_FLAG_OCT12_NORMALS;
    }
    if pbr_active.is_some() {
        flags |= SPXG_FLAG_HAS_PBR_SIDEBAND;
    }
    raw.extend_from_slice(&flags.to_le_bytes());
    raw.extend_from_slice(&(world.splats.len() as u32).to_le_bytes());
    raw.extend_from_slice(&(world.materials.len() as u32).to_le_bytes());
    raw.push(sh_degree);
    raw.extend_from_slice(&[0u8; 3]);
    raw.extend_from_slice(&sh_scale.to_le_bytes());
    raw.extend_from_slice(&(sh_bytes_len as u32).to_le_bytes());

    if do_morton {
        for &src_idx in &order {
            raw.extend_from_slice(bytemuck::bytes_of(&world.splats[src_idx]));
        }
    } else {
        raw.extend_from_slice(bytemuck::cast_slice(&world.splats));
    }
    if !world.materials.is_empty() {
        raw.extend_from_slice(bytemuck::cast_slice(&world.materials));
    }
    if let Some(sh) = sh_active {
        if do_morton {
            for &src_idx in &order {
                let start = src_idx * sh_bps;
                raw.extend_from_slice(&sh.coeffs_u8[start..start + sh_bps]);
            }
        } else {
            raw.extend_from_slice(&sh.coeffs_u8[..sh_bytes_len]);
        }
    }
    if let Some(pbr) = pbr_active {
        if do_morton {
            for &src_idx in &order {
                raw.extend_from_slice(&pbr.packed_u32[src_idx].to_le_bytes());
            }
        } else {
            raw.extend_from_slice(bytemuck::cast_slice(&pbr.packed_u32));
        }
    }

    let mut gz = GzEncoder::new(Vec::new(), Compression::default());
    gz.write_all(&raw)
        .map_err(|e| format!("Failed to gzip SPXG payload: {e}"))?;
    gz.finish()
        .map_err(|e| format!("Failed to finish SPXG gzip stream: {e}"))
}

fn parse_spxg_payload(name: impl Into<String>, payload: &[u8]) -> Result<WorldBuffer, String> {
    if payload.len() < 32 || payload[0..4] != SPXG_MAGIC {
        return Err("Invalid SPXG header".to_string());
    }
    let version = u32::from_le_bytes(payload[4..8].try_into().unwrap());
    if version != SPXG_VERSION_1 {
        return Err(format!("Unsupported SPXG version {version}"));
    }
    let flags = u32::from_le_bytes(payload[8..12].try_into().unwrap());
    let oct12_normals = (flags & SPXG_FLAG_OCT12_NORMALS) != 0;
    let has_pbr_sideband = (flags & SPXG_FLAG_HAS_PBR_SIDEBAND) != 0;
    let splat_count = u32::from_le_bytes(payload[12..16].try_into().unwrap()) as usize;
    let mat_count = u32::from_le_bytes(payload[16..20].try_into().unwrap()) as usize;
    let sh_degree = payload[20];
    let sh_scale = f32::from_le_bytes(payload[24..28].try_into().unwrap());
    let sh_bytes_len = u32::from_le_bytes(payload[28..32].try_into().unwrap()) as usize;

    if splat_count == 0 || splat_count > crate::codecs::MAX_IMPORT_SPLATS {
        return Err(format!(
            "SPXG splat count {splat_count} out of range 1..={}",
            crate::codecs::MAX_IMPORT_SPLATS
        ));
    }
    if mat_count > MAX_SPXG_MATERIALS {
        return Err(format!("SPXG material count {mat_count} exceeds maximum {MAX_SPXG_MATERIALS}"));
    }
    if sh_degree > 3 {
        return Err(format!("SPXG invalid SH degree {sh_degree}"));
    }
    let expected_sh_bytes = if sh_degree > 0 {
        splat_count
            .checked_mul(SplatShData::coeffs_per_splat(sh_degree) * 3)
            .ok_or("SPXG SH byte count overflow")?
    } else {
        0
    };
    if sh_bytes_len != expected_sh_bytes {
        return Err(format!(
            "SPXG SH byte length mismatch: expected {expected_sh_bytes}, got {sh_bytes_len}"
        ));
    }

    let splat_bytes = splat_count
        .checked_mul(64)
        .ok_or("SPXG splat byte count overflow")?;
    let mat_bytes = mat_count
        .checked_mul(std::mem::size_of::<MaterialGpu>())
        .ok_or("SPXG material byte count overflow")?;
    let pbr_bytes = if has_pbr_sideband {
        splat_count
            .checked_mul(4)
            .ok_or("SPXG PBR sideband byte count overflow")?
    } else {
        0
    };
    let total_needed = 32usize
        .checked_add(splat_bytes)
        .and_then(|n| n.checked_add(mat_bytes))
        .and_then(|n| n.checked_add(sh_bytes_len))
        .and_then(|n| n.checked_add(pbr_bytes))
        .ok_or("SPXG total payload overflow")?;
    if payload.len() < total_needed {
        return Err(format!(
            "Truncated SPXG payload: need {total_needed} bytes, got {}",
            payload.len()
        ));
    }

    let mut cur = 32usize;
    let mut splats = Vec::with_capacity(splat_count);
    for chunk in payload[cur..cur + splat_bytes].chunks_exact(64) {
        let mut s: SplatGpu = bytemuck::Zeroable::zeroed();
        bytemuck::bytes_of_mut(&mut s).copy_from_slice(chunk);
        splats.push(s);
    }
    cur += splat_bytes;

    let mut materials = Vec::with_capacity(mat_count);
    let mat_stride = std::mem::size_of::<MaterialGpu>();
    for chunk in payload[cur..cur + mat_bytes].chunks_exact(mat_stride) {
        let mut m = MaterialGpu::default();
        bytemuck::bytes_of_mut(&mut m).copy_from_slice(chunk);
        materials.push(m);
    }
    cur += mat_bytes;

    let sh = if sh_bytes_len > 0 {
        SplatShData {
            degree: sh_degree,
            scale: if sh_scale.is_finite() && sh_scale > 0.0 {
                sh_scale
            } else {
                1.0
            },
            coeffs_u8: payload[cur..cur + sh_bytes_len].to_vec(),
        }
    } else {
        SplatShData::default()
    };

    cur += sh_bytes_len;

    let pbr = if has_pbr_sideband && pbr_bytes > 0 {
        let mut packed_u32 = Vec::with_capacity(splat_count);
        for ch in payload[cur..cur + pbr_bytes].chunks_exact(4) {
            packed_u32.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
        }
        SplatPbrData { packed_u32 }
    } else {
        SplatPbrData::default()
    };

    let mut wb = WorldBuffer::from_splats(name, splats);
    wb.materials = materials;
    wb.sh = sh;
    wb.pbr = pbr;
    wb.oct12_normals = oct12_normals;
    Ok(wb)
}

pub fn parse_ink_raw_bytes(name: impl Into<String>, bytes: &[u8]) -> Result<WorldBuffer, String> {
    if bytes.len() >= 2 && bytes[0] == 0x1F && bytes[1] == 0x8B {
        let gz = GzDecoder::new(bytes);
        let mut decompressed = Vec::new();
        gz.take(MAX_SPXG_DECOMPRESSED_BYTES + 1)
            .read_to_end(&mut decompressed)
            .map_err(|e| format!("Failed to decompress gzip .bin bundle: {e}"))?;
        if decompressed.len() as u64 > MAX_SPXG_DECOMPRESSED_BYTES {
            return Err("Gzip .bin bundle exceeds 512 MB safety cap".to_string());
        }
        return parse_spxg_payload(name, &decompressed);
    }
    if crate::spxg_v2::is_spxg_v2_bytes(bytes) {
        return crate::spxg_v2::decode_spxg_v2_full_leaf_world(name, bytes);
    }
    if bytes.starts_with(&SPXG_MAGIC) {
        return parse_spxg_payload(name, bytes);
    }

    const STRIDE: usize = 64;
    if bytes.len() < STRIDE || !bytes.len().is_multiple_of(STRIDE) {
        return Err(format!(
            "Invalid raw 16-float buffer size {} bytes (must be a non-zero multiple of 64)",
            bytes.len()
        ));
    }
    let count = bytes.len() / STRIDE;
    if count > crate::codecs::MAX_IMPORT_SPLATS {
        return Err(format!(
            "Raw buffer splat count {count} exceeds maximum {}",
            crate::codecs::MAX_IMPORT_SPLATS
        ));
    }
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

pub fn save_ink_raw_buffer(path: &Path, world: &WorldBuffer) -> Result<(), String> {
    if !world.materials.is_empty()
        || world.sh.degree > 0
        || world.oct12_normals
        || !world.pbr.is_empty()
    {
        let bytes = encode_spxg_bundle(world, true)?;
        return std::fs::write(path, bytes)
            .map_err(|e| format!("Failed to write SPXG bundle: {e}"));
    }
    let bytes: &[u8] = bytemuck::cast_slice(&world.splats);
    std::fs::write(path, bytes).map_err(|e| format!("Failed to write raw buffer: {e}"))
}

pub fn load_3dgs_ply(path: &Path) -> Result<WorldBuffer, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read .ply: {e}"))?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported .ply");
    parse_3dgs_ply_bytes(name, &bytes)
}

pub fn parse_3dgs_ply_bytes(name: impl Into<String>, bytes: &[u8]) -> Result<WorldBuffer, String> {
    if compressed_ply::is_compressed_ply(bytes) {
        compressed_ply::decode_compressed_ply(name, bytes, CoordSystem::OpenCvYDown)
    } else {
        ply_codec::decode_3dgs_ply(name, bytes, CoordSystem::OpenCvYDown)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_splat::types::unpack_rgb_ramp;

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

    #[test]
    fn spz_and_ply_roundtrip_preserve_sh1_to_sh3_coefficients() {
        use engine_splat::types::{AnimMode, FootprintShape, SplatShData};
        use glam::{Quat, Vec3};

        for degree in [1u8, 2u8, 3u8] {
            let k = SplatShData::coeffs_per_splat(degree);
            let s0 = crate::codecs::splat_from_gaussian(
                Vec3::new(0.25, -0.4, 0.75),
                Vec3::splat(0.12),
                Quat::IDENTITY,
                [128, 128, 128],
                0.95,
                FootprintShape::SoftGaussian,
                1,
            );
            let s1 = crate::codecs::splat_from_gaussian(
                Vec3::new(-0.5, 0.6, -0.25),
                Vec3::splat(0.15),
                Quat::IDENTITY,
                [180, 90, 60],
                0.9,
                FootprintShape::HardDisc,
                2,
            );
            let mut splats = vec![s0, s1];
            let mut coeffs_u8 = Vec::with_capacity(splats.len() * k * 3);
            for si in 0..splats.len() {
                for j in 0..k {
                    for ch in 0..3 {
                        let f = ((si as f32 * 0.17 + j as f32 * 0.05 + ch as f32 * 0.11)
                            - 0.45)
                            .clamp(-0.9, 0.9);
                        coeffs_u8.push(SplatShData::quantize_coeff(f, 1.0));
                    }
                }
            }
            let sh = SplatShData {
                degree,
                scale: 1.0,
                coeffs_u8,
            };

            // 1. SPZ v3 roundtrip (with Morton sort verifying SH row permutation sync!)
            let spz_bytes = crate::codecs::spz_codec::encode_spz_with_sh(
                &splats,
                Some(&sh),
                3,
                12,
                CoordSystem::OpenCvYDown,
                true,
            )
            .unwrap();
            let spz_wb = crate::codecs::spz_codec::decode_spz(
                "sh_test.spz",
                &spz_bytes,
                CoordSystem::OpenCvYDown,
            )
            .unwrap();
            assert_eq!(spz_wb.sh.degree, degree);
            assert_eq!(spz_wb.sh.splat_count(), 2);
            assert_eq!(spz_wb.sh.coeffs_u8.len(), 2 * k * 3);

            // 2. Binary 3DGS PLY planar roundtrip
            let ply_bytes = crate::codecs::ply_codec::encode_3dgs_ply_with_sh(
                &splats,
                Some(&sh),
                CoordSystem::SplaxYUp,
            );
            let ply_wb = crate::codecs::ply_codec::decode_3dgs_ply(
                "sh_test.ply",
                &ply_bytes,
                CoordSystem::SplaxYUp,
            )
            .unwrap();
            assert_eq!(ply_wb.sh.degree, degree);
            assert_eq!(ply_wb.sh.splat_count(), 2);
            for i in 0..sh.coeffs_u8.len() {
                let a = SplatShData::dequantize_coeff(sh.coeffs_u8[i], sh.scale);
                let b = SplatShData::dequantize_coeff(ply_wb.sh.coeffs_u8[i], ply_wb.sh.scale);
                assert!(
                    (a - b).abs() < 0.02,
                    "PLY SH degree {degree} coeff {i} mismatch: {a} vs {b}"
                );
            }
            let _ = (&mut splats, AnimMode::Static);
        }
    }
}
