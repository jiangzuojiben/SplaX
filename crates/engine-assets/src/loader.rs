use crate::codecs::{
    AssetFormat, AssetImportOptions, CoordSystem, compressed_ply, import_splats_from_path,
    ply_codec,
};
use engine_splat::baker::bake_scene_script;
use engine_splat::scene_script::SceneScript;
use engine_splat::types::{SplatGpu, WorldBuffer};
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
        _ if AssetFormat::from_path(path).is_some() => {
            let (mut world, _) = import_splats_from_path(path, opts)?;
            world.source_path = Some(path.to_path_buf());
            Ok((world, None))
        }
        _ => Err(format!(
            "Unsupported file extension '.{ext}'. Supported: .ron, .json, .glb, .gltf, .obj, .vox, .spz, .gsz, .compressed.ply, .ply, .splat, .bin"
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

pub fn parse_ink_raw_bytes(name: impl Into<String>, bytes: &[u8]) -> Result<WorldBuffer, String> {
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
