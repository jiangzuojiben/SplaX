//! Offline SPXLITE (`SPXL` v1) lightweight 3DGS scene baker for Xiaohongshu MiniTool,
//! Bilibili MiniGame, and WebGL2 fallback previews.
//!
//! Binary layout (`SPXL` v1, little-endian):
//! - Header (40 bytes):
//!   - `[0..4]`   magic `"SPXL"`
//!   - `[4..8]`   version `u32 = 1`
//!   - `[8..12]`  splat_count `u32`
//!   - `[12..16]` flags `u32` (0)
//!   - `[16..28]` bounds_min `[f32; 3]`
//!   - `[28..40]` bounds_max `[f32; 3]`
//! - Per-splat payload (20 bytes):
//!   - `px, py, pz: u16` (6B) quantized inside `[bounds_min, bounds_max]`
//!   - `rx, ry, rz: u8`  (3B) log2-quantized stddev `[-9.0 .. 3.0]`
//!   - `nx, ny, nz: i8`  (3B) surface normal `[-127 .. 127]`
//!   - `r, g, b, a: u8`  (4B) sRGB color + opacity
//!   - `c01, c02, c12: i8` (3B) normalized off-diagonal covariance correlation `[-127 .. 127]`
//!   - `flags: u8`       (1B) bit 0 = volumetric, bits 1..7 = group id

use base64::Engine as _;
use engine_assets::asset_server::{AssetByteSource, AssetServer};
use engine_ecs::components::{CameraComp, DirectionalLightComp, ScriptComp, Tags, Transform};
use engine_scene::scene_doc::{SceneDoc, assemble_scene_instances, expand_prefab_refs_in_world};
use engine_splat::types::{SplatGpu, unpack_normal_anim, unpack_rgb_ramp};
use engine_ui::{UiCanvasComp, UiNode};
use engine_vfs::{ProjectContext, Vfs};
use glam::{EulerRot, Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const SPXL_MAGIC: &[u8; 4] = b"SPXL";
pub const SPXL_VERSION: u32 = 1;
pub const SPXL_HEADER_BYTES: usize = 40;
pub const SPXL_STRIDE_BYTES: usize = 20;
pub const SPXL_LOG_MIN: f32 = -9.0;
pub const SPXL_LOG_MAX: f32 = 3.0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpxLiteCamera {
    pub pos: [f32; 3],
    pub target: [f32; 3],
    pub fov_deg: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpxLiteLight {
    pub dir: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpxLiteHotspot {
    pub id: u64,
    pub name: String,
    pub pos: [f32; 3],
    pub tags: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpxLiteEntityScript {
    pub id: u64,
    pub name: String,
    pub module: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpxLiteUiNode {
    pub id: String,
    pub text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpxLiteMeta {
    pub scene_name: String,
    pub startup_scene: String,
    pub splat_count: usize,
    pub original_splat_count: usize,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub camera: SpxLiteCamera,
    pub light: SpxLiteLight,
    pub autoloads: Vec<String>,
    pub entity_scripts: Vec<SpxLiteEntityScript>,
    pub ui_nodes: Vec<SpxLiteUiNode>,
    pub hotspots: Vec<SpxLiteHotspot>,
}

#[derive(Clone, Debug)]
pub struct SpxLiteBakeOutput {
    pub spxl_bytes: Vec<u8>,
    pub meta: SpxLiteMeta,
    pub luau_sources: BTreeMap<String, String>,
}

struct VfsAssetBridge(Arc<dyn Vfs>);

impl AssetByteSource for VfsAssetBridge {
    fn read_bytes(&self, uri: &str) -> Result<Vec<u8>, String> {
        self.0.read_res_bytes(uri)
    }

    fn exists(&self, uri: &str) -> bool {
        self.0.exists_res(uri)
    }
}

fn quantize_log_scale(sigma: f32) -> u8 {
    let l = sigma.max(1e-5).log2();
    let t = ((l - SPXL_LOG_MIN) / (SPXL_LOG_MAX - SPXL_LOG_MIN)).clamp(0.0, 1.0);
    (t * 255.0).round() as u8
}

fn quantize_signed_unit(v: f32) -> i8 {
    (v.clamp(-1.0, 1.0) * 127.0).round() as i8
}

fn collect_ui_labels(node: &UiNode, out: &mut Vec<SpxLiteUiNode>) {
    if !node.id.is_empty() && !node.text.is_empty() {
        out.push(SpxLiteUiNode {
            id: node.id.clone(),
            text: node.text.clone(),
        });
    }
    for c in &node.children {
        collect_ui_labels(c, out);
    }
}

fn transform_quat(tf: &Transform) -> Quat {
    Quat::from_euler(
        EulerRot::YXZ,
        tf.rot_deg[1].to_radians(),
        tf.rot_deg[0].to_radians(),
        tf.rot_deg[2].to_radians(),
    )
}

/// Encode world-space `SplatGpu` points into compact `SPXL` v1 binary (20 B/splat + 40 B header).
/// Uses InstantGS O(N) histogram radix-select + multi-view transmittance/sensitivity evidence pruning
/// and binary-entropy opacity sharpening instead of naive `O(N log N)` `opacity * radius` decimation.
#[allow(dead_code)]
pub fn encode_spxl_v1(splats: &[SplatGpu], max_splats: usize) -> (Vec<u8>, [f32; 3], [f32; 3]) {
    encode_spxl_v1_with_refine(splats, max_splats, 0)
}

/// Encode world-space `SplatGpu` points into `SPXL` v1 with optional WebGPU multi-view differentiable polish (`refine_iters > 0`).
pub fn encode_spxl_v1_with_refine(
    splats: &[SplatGpu],
    max_splats: usize,
    refine_iters: u32,
) -> (Vec<u8>, [f32; 3], [f32; 3]) {
    let mut pruned_owned: Option<Vec<SplatGpu>> = if splats.len() <= max_splats || max_splats == 0 {
        None
    } else {
        Some(engine_splat::prune_refine::prune_splats_evidence_guided(
            splats,
            max_splats,
            &engine_splat::prune_refine::PruneConfig::default(),
        ))
    };
    if refine_iters > 0 {
        if let Some(ref mut proxy) = pruned_owned {
            if !proxy.is_empty() {
                if let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() {
                    let cams = engine_fit::build_orbit_refinement_cameras(splats, 6);
                    let bg = [0.05, 0.06, 0.08];
                    if let Ok(ref_views) = engine_fit::render_reference_views_from_splats(
                        &gpu.device,
                        &gpu.queue,
                        splats,
                        &cams,
                        128,
                        128,
                        bg,
                    ) {
                        if let Ok((polished, _rep)) = engine_fit::refine_proxy_splats_against_views(
                            &gpu.device,
                            &gpu.queue,
                            &ref_views,
                            proxy,
                            refine_iters,
                            bg,
                        ) {
                            if !polished.is_empty() {
                                *proxy = polished;
                            }
                        }
                    }
                }
            }
        }
    }
    let selected: &[SplatGpu] = pruned_owned.as_deref().unwrap_or(splats);

    let (bmin, bmax) = if selected.is_empty() {
        (Vec3::splat(-1.0), Vec3::splat(1.0))
    } else {
        let mut mn = Vec3::splat(f32::INFINITY);
        let mut mx = Vec3::splat(f32::NEG_INFINITY);
        for sp in selected {
            let p = sp.position();
            if p.is_finite() {
                mn = mn.min(p);
                mx = mx.max(p);
            }
        }
        if !mn.is_finite() || !mx.is_finite() {
            (Vec3::splat(-1.0), Vec3::splat(1.0))
        } else {
            // Ensure non-zero extent on every axis
            let eps = Vec3::splat(1e-3);
            (mn - eps, mx + eps)
        }
    };

    let span = (bmax - bmin).max(Vec3::splat(1e-4));
    let count = selected.len();
    let mut bytes = Vec::with_capacity(SPXL_HEADER_BYTES + count * SPXL_STRIDE_BYTES);
    bytes.extend_from_slice(SPXL_MAGIC);
    bytes.extend_from_slice(&SPXL_VERSION.to_le_bytes());
    bytes.extend_from_slice(&(count as u32).to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    for v in bmin.to_array() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for v in bmax.to_array() {
        bytes.extend_from_slice(&v.to_le_bytes());
    }

    for sp in selected {
        let p = sp.position();
        let norm = ((p - bmin) / span).clamp(Vec3::ZERO, Vec3::ONE);
        let qx = (norm.x * 65535.0).round() as u16;
        let qy = (norm.y * 65535.0).round() as u16;
        let qz = (norm.z * 65535.0).round() as u16;
        bytes.extend_from_slice(&qx.to_le_bytes());
        bytes.extend_from_slice(&qy.to_le_bytes());
        bytes.extend_from_slice(&qz.to_le_bytes());

        let cov = sp.cov3d();
        let sx = cov[0].max(1e-6).sqrt();
        let sy = cov[3].max(1e-6).sqrt();
        let sz = cov[5].max(1e-6).sqrt();
        bytes.push(quantize_log_scale(sx));
        bytes.push(quantize_log_scale(sy));
        bytes.push(quantize_log_scale(sz));

        let (n, _) = unpack_normal_anim(sp.anim_extra[3]);
        bytes.push(quantize_signed_unit(n.x) as u8);
        bytes.push(quantize_signed_unit(n.y) as u8);
        bytes.push(quantize_signed_unit(n.z) as u8);

        let (rgb, _) = unpack_rgb_ramp(sp.cov0_color[3]);
        let alpha = (sp.pos_density[3].clamp(0.0, 1.0) * 255.0).round() as u8;
        bytes.push(rgb[0]);
        bytes.push(rgb[1]);
        bytes.push(rgb[2]);
        bytes.push(alpha);

        let c01 = cov[1] / (sx * sy).max(1e-6);
        let c02 = cov[2] / (sx * sz).max(1e-6);
        let c12 = cov[4] / (sy * sz).max(1e-6);
        bytes.push(quantize_signed_unit(c01) as u8);
        bytes.push(quantize_signed_unit(c02) as u8);
        bytes.push(quantize_signed_unit(c12) as u8);

        let flags: u8 = if sp.is_volumetric_media() { 1 } else { 0 };
        bytes.push(flags);
    }

    (bytes, bmin.to_array(), bmax.to_array())
}

/// Collect all `.luau` script sources under the project's `scripts/` directory, normalized to
/// SplaX module names (e.g. `"autoloads/game_manager"`, `"behaviors/player"`).
pub fn collect_project_luau_sources(ctx: &ProjectContext) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let scripts_dir = ctx.manifest.paths.scripts.trim_matches('/');
    let prefix = format!("{scripts_dir}/");
    for rel in ctx.vfs.list_res_dir(scripts_dir) {
        if !rel.ends_with(".luau") || rel.ends_with(".d.luau") {
            continue;
        }
        let mod_name = rel
            .strip_prefix(&prefix)
            .unwrap_or(&rel)
            .trim_end_matches(".luau")
            .replace('\\', "/");
        if let Ok(src) = ctx.vfs.read_res_string(&format!("res://{rel}")) {
            out.insert(mod_name, src);
        }
    }
    out
}

/// Bake a project's startup scene into a compact `SpxLiteBakeOutput` ready for Xiaohongshu
/// MiniTool, Bilibili MiniGame, or WebGL2 fallback preview.
#[allow(dead_code)]
pub fn bake_project_to_spxlite(
    ctx: &ProjectContext,
    max_splats: usize,
) -> Result<SpxLiteBakeOutput, String> {
    bake_project_to_spxlite_with_options(ctx, max_splats, false)
}

pub fn bake_project_to_spxlite_with_options(
    ctx: &ProjectContext,
    max_splats: usize,
    refine_spxl: bool,
) -> Result<SpxLiteBakeOutput, String> {
    engine_scene::plugins::ensure_builtin_components_registered();

    let startup = ctx.manifest.startup_scene.clone();
    let doc = if ctx.vfs.exists_res(&startup) {
        SceneDoc::load_from_vfs(ctx.vfs.as_ref(), &startup)?
    } else {
        // Fallback: find first .ron file in scenes/
        let first_scene = ctx
            .vfs
            .list_res_dir("scenes")
            .into_iter()
            .find(|p| p.ends_with(".ron"))
            .map(|p| format!("res://{p}"));
        if let Some(uri) = first_scene {
            SceneDoc::load_from_vfs(ctx.vfs.as_ref(), &uri)?
        } else {
            return Err(format!(
                "Startup scene '{startup}' not found and no fallback .ron scene exists under scenes/"
            ));
        }
    };

    let mut world = doc.to_world();
    let mut assets = AssetServer::new();
    let _ = expand_prefab_refs_in_world(&mut world, ctx.vfs.as_ref());
    assets.set_base_dir(ctx.vfs.project_root().map(|p| p.to_path_buf()));
    assets.set_byte_source(Some(Arc::new(VfsAssetBridge(Arc::clone(&ctx.vfs)))));

    let assembled = assemble_scene_instances(&world, &mut assets, None);
    let mut world_splats: Vec<SplatGpu> = Vec::with_capacity(assembled.local_splats.len());
    for (sp, &iid) in assembled
        .local_splats
        .iter()
        .zip(assembled.splat_instance_ids.iter())
    {
        if let Some(inst) = assembled.instances.get(iid as usize) {
            let model = Mat4::from_cols_array_2d(&inst.model);
            world_splats.push(sp.transformed(model));
        } else {
            world_splats.push(*sp);
        }
    }
    let original_splat_count = world_splats.len();
    let refine_iters = if refine_spxl { 80 } else { 0 };
    let (spxl_bytes, bounds_min, bounds_max) =
        encode_spxl_v1_with_refine(&world_splats, max_splats, refine_iters);
    let splat_count = (spxl_bytes.len().saturating_sub(SPXL_HEADER_BYTES)) / SPXL_STRIDE_BYTES;

    let center = (Vec3::from_array(bounds_min) + Vec3::from_array(bounds_max)) * 0.5;
    let radius = (Vec3::from_array(bounds_max) - Vec3::from_array(bounds_min))
        .length()
        .max(2.0)
        * 0.5;

    let mut camera = SpxLiteCamera {
        pos: (center + Vec3::new(radius * 1.4, radius * 0.9, radius * 1.8)).to_array(),
        target: center.to_array(),
        fov_deg: 50.0,
    };
    let mut light = SpxLiteLight {
        dir: Vec3::new(0.45, 0.82, 0.35).normalize().to_array(),
        color: [1.0, 0.98, 0.94],
        intensity: 1.25,
    };
    let mut entity_scripts = Vec::new();
    let mut ui_nodes = Vec::new();
    let mut hotspots = Vec::new();

    for &eid in world.entity_ids() {
        let Some(he) = world.hecs_entity(eid) else {
            continue;
        };
        let bp = world.export_blueprint(eid).unwrap_or_default();
        let tf = world
            .ecs
            .get::<&Transform>(he)
            .map(|t| *t)
            .unwrap_or_default();

        let tf_pos = Vec3::from_array(tf.pos);
        let tf_rot = transform_quat(&tf);

        if let Ok(cam) = world.ecs.get::<&CameraComp>(he) {
            let fwd = tf_rot * (-Vec3::Z);
            let look_dist = (tf_pos - center).length().clamp(2.0, 50.0);
            camera = SpxLiteCamera {
                pos: tf_pos.to_array(),
                target: (tf_pos + fwd * look_dist).to_array(),
                fov_deg: cam.fov_y_deg.clamp(25.0, 100.0),
            };
        }
        if let Ok(dl) = world.ecs.get::<&DirectionalLightComp>(he) {
            let d = (tf_rot * (-Vec3::Z)).normalize_or_zero();
            light = SpxLiteLight {
                dir: if d.length_squared() > 1e-4 {
                    (-d).to_array()
                } else {
                    [0.45, 0.82, 0.35]
                },
                color: dl.color,
                intensity: dl.intensity.clamp(0.1, 8.0),
            };
        }
        if let Ok(sc) = world.ecs.get::<&ScriptComp>(he) {
            if sc.enabled && !sc.script_path.trim().is_empty() {
                entity_scripts.push(SpxLiteEntityScript {
                    id: eid.0,
                    name: bp.name.clone(),
                    module: sc
                        .script_path
                        .trim_end_matches(".luau")
                        .replace('\\', "/"),
                });
            }
        }
        if let Ok(canvas) = world.ecs.get::<&UiCanvasComp>(he) {
            collect_ui_labels(&canvas.root, &mut ui_nodes);
        }
        let tags: Vec<String> = world
            .ecs
            .get::<&Tags>(he)
            .map(|t| t.0.clone())
            .unwrap_or_default();
        if !tags.is_empty() || world.ecs.get::<&ScriptComp>(he).is_ok() {
            hotspots.push(SpxLiteHotspot {
                id: eid.0,
                name: bp.name,
                pos: tf_pos.to_array(),
                tags,
            });
        }
    }

    let luau_sources = collect_project_luau_sources(ctx);

    let meta = SpxLiteMeta {
        scene_name: world.meta.name.clone(),
        startup_scene: startup,
        splat_count,
        original_splat_count,
        bounds_min,
        bounds_max,
        camera,
        light,
        autoloads: ctx.manifest.scripts.autoloads.clone(),
        entity_scripts,
        ui_nodes,
        hotspots,
    };

    Ok(SpxLiteBakeOutput {
        spxl_bytes,
        meta,
        luau_sources,
    })
}

/// Emit an offline, zero-`fetch` JS data module (`scene_data.js`) embedding `meta` and base64 `SPXL` bytes.
/// Works under strict `connect-src 'none'`, `file://`, and DOM-less MiniGame runtimes.
pub fn render_spxlite_data_js(bake: &SpxLiteBakeOutput) -> String {
    let b64 = base64::engine::general_purpose::STANDARD.encode(&bake.spxl_bytes);
    let meta_json = serde_json::to_string(&bake.meta).unwrap_or_else(|_| "{}".to_string());
    format!(
        "// Auto-generated offline SplaX Lite 3DGS scene payload (SPXL v1)\n(function (root) {{\n  \"use strict\";\n  root.__SPLAX_LITE_SCENE__ = {{\n    meta: {meta_json},\n    spxl_b64: \"{b64}\"\n  }};\n}})(typeof globalThis !== \"undefined\" ? globalThis : (typeof window !== \"undefined\" ? window : this));\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_render_config::render_settings::{AnimMode, FootprintShape};

    #[test]
    fn spxl_v1_encodes_header_and_decimates_deterministically() {
        let mut splats = Vec::new();
        for i in 0..200 {
            let x = (i as f32) * 0.05;
            splats.push(SplatGpu::new(
                Vec3::new(x, 0.5, -1.0),
                0.85,
                [0.04, 0.0, 0.0, 0.04, 0.0, 0.04],
                [200, 120, 80],
                0,
                0,
                FootprintShape::SoftGaussian,
                0,
                Vec3::Y,
                AnimMode::default(),
                0.0,
                0.0,
                0.0,
            ));
        }
        let (bytes, bmin, bmax) = encode_spxl_v1(&splats, 64);
        assert_eq!(&bytes[0..4], SPXL_MAGIC);
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        assert_eq!(count, 64);
        assert_eq!(bytes.len(), SPXL_HEADER_BYTES + 64 * SPXL_STRIDE_BYTES);
        assert!(bmax[0] > bmin[0]);
    }
}
