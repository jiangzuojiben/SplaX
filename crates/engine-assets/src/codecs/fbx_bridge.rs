//! Optional native-only external `.fbx` converter bridge.
//! Keeps core SplaX codecs 100% pure Rust & WASM-safe: when a user imports an `.fbx` file on desktop,
//! we check if `fbx2gltf` or `blender` is installed on PATH, invoke it to convert the `.fbx` to a
//! temporary `.glb`, and feed that `.glb` directly into `gltf_codec::decode_glb`.
//! If neither external tool is installed (or on `wasm32`), returns a clear, actionable message.

use crate::codecs::AssetImportOptions;
#[cfg(not(target_arch = "wasm32"))]
use crate::codecs::gltf_codec;
use engine_splat::types::WorldBuffer;
use std::path::Path;

/// Detected local FBX conversion backend on the host machine.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FbxBridgeBackend {
    Fbx2Gltf,
    Blender,
}

impl FbxBridgeBackend {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fbx2Gltf => "FBX2glTF",
            Self::Blender => "Blender CLI",
        }
    }
}

/// Probe whether `FBX2glTF` / `fbx2gltf` or `blender` is available on the host machine.
pub fn detect_fbx_bridge() -> Option<FbxBridgeBackend> {
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if command_exists("FBX2glTF") || command_exists("fbx2gltf") {
            return Some(FbxBridgeBackend::Fbx2Gltf);
        }
        if command_exists("blender") {
            return Some(FbxBridgeBackend::Blender);
        }
        None
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn command_exists(bin: &str) -> bool {
    std::process::Command::new(bin)
        .arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok()
}

/// Convert an `.fbx` file on disk to a temporary `.glb` via `FBX2glTF` or `blender`,
/// then decode it via SplaX's full glTF 2.0 + skeleton + animation pipeline.
pub fn import_fbx_via_bridge(
    path: &Path,
    opts: &AssetImportOptions,
) -> Result<WorldBuffer, String> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (path, opts);
        Err("Direct .fbx import requires native desktop with Blender or FBX2glTF installed; please convert .fbx to .glb for WebAssembly.".to_string())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(backend) = detect_fbx_bridge() else {
            return Err(format!(
                "Cannot import '{}': SplaX keeps core codecs 100% pure Rust/WASM-safe and delegates .fbx to an external converter, \
                 but neither `FBX2glTF` nor `blender` was found on PATH. Install Blender or FBX2glTF, or export your model as .glb/.gltf.",
                path.display()
            ));
        };

        let tmp_dir = std::env::temp_dir().join("splax_fbx_bridge");
        std::fs::create_dir_all(&tmp_dir)
            .map_err(|e| format!("Failed to create FBX bridge temp dir: {e}"))?;
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("imported_fbx");
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let out_glb = tmp_dir.join(format!("{stem}_{nonce}.glb"));

        let status = match backend {
            FbxBridgeBackend::Fbx2Gltf => {
                let bin = if command_exists("FBX2glTF") {
                    "FBX2glTF"
                } else {
                    "fbx2gltf"
                };
                std::process::Command::new(bin)
                    .arg("--binary")
                    .arg("--input")
                    .arg(path)
                    .arg("--output")
                    .arg(&out_glb)
                    .output()
                    .map_err(|e| format!("Failed to launch {bin}: {e}"))?
            }
            FbxBridgeBackend::Blender => {
                // Inline Python script: clean default scene, import FBX, export GLB with skins & animations.
                let py = format!(
                    "import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); \
                     bpy.ops.import_scene.fbx(filepath=r'{}'); \
                     bpy.ops.export_scene.gltf(filepath=r'{}', export_format='GLB', export_materials='EXPORT', export_skins=True, export_animations=True)",
                    path.display().to_string().replace('\'', "\\'"),
                    out_glb.display().to_string().replace('\'', "\\'"),
                );
                std::process::Command::new("blender")
                    .args(["--background", "--python-expr", &py])
                    .output()
                    .map_err(|e| format!("Failed to launch blender CLI: {e}"))?
            }
        };

        if !status.status.success() || !out_glb.exists() {
            let stderr = String::from_utf8_lossy(&status.stderr);
            let _ = std::fs::remove_file(&out_glb);
            return Err(format!(
                "FBX conversion via {} failed: {}",
                backend.label(),
                stderr.trim()
            ));
        }

        let glb_bytes = std::fs::read(&out_glb)
            .map_err(|e| format!("Failed to read converted GLB '{}': {e}", out_glb.display()));
        let _ = std::fs::remove_file(&out_glb);
        let glb_bytes = glb_bytes?;

        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Imported FBX");
        let mut wb = gltf_codec::decode_glb(name, &glb_bytes, opts)?;
        wb.import_warnings.push(format!(
            "Converted from .fbx via local {} bridge",
            backend.label()
        ));
        Ok(wb)
    }
}
