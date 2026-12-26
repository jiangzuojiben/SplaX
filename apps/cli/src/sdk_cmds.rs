//! Phase 3 Closed-Source SDK CLI Subcommands (Live & Offline Parity):
//! - `splax script {check, test, run, types, reload, logs}`
//! - `splax ui {inspect, click, set-text}`
//! - `splax input {key-down, key-up, tap, mouse-move, click, action}`
//! - `splax prefab {create, instantiate, inspect}`
//! - `splax save {inspect, clear}`
//! - `splax scene {new, load, save, presets}`
//! - `splax rpc discover` (OpenRPC 1.3.2!)

use engine_assets::asset_server::{AssetByteSource, AssetServer};
use engine_assets::codecs::{AssetExportOptions, AssetFormat, export_splats_to_path};
use engine_render_config::render_settings::{AnimMode, FootprintShape};
use engine_ecs::components::{CsgGroupComp, DynamicSplatComp, EntityId, ScriptComp, SplatAssetRefComp, Tags};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_runtime::ui_bridge::{find_clickable_ui_node, inspect_world_ui, set_world_ui_text};
use engine_scene::scene_doc::{SceneDoc, assemble_scene_instances, expand_prefab_refs_in_world};
use engine_script::{LuauRuntime, generate_luau_type_stubs, generate_luaurc_json};
use engine_splat::ProceduralSdfComp;
use engine_splat::types::SplatGpu;
use engine_vfs::{ProjectContext, Vfs};
use glam::{Mat3, Mat4, Quat, Vec3};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// `splax script types [--project <dir>]` — write `.splax/types/splax.d.luau` & `.luaurc`.
pub fn run_script_types(project_opt: Option<&Path>) -> Result<serde_json::Value, String> {
    let ctx = ProjectContext::discover(project_opt)?;
    let root = ctx
        .vfs
        .project_root()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let types_dir = root.join(".splax").join("types");
    std::fs::create_dir_all(&types_dir)
        .map_err(|e| format!("Failed to create {}: {e}", types_dir.display()))?;
    let d_luau_path = types_dir.join("splax.d.luau");
    std::fs::write(&d_luau_path, generate_luau_type_stubs())
        .map_err(|e| format!("Failed to write {}: {e}", d_luau_path.display()))?;
    let luaurc_path = root.join(".luaurc");
    let luaurc = generate_luaurc_json(&ctx.manifest.paths.scripts, &ctx.manifest.scripts.require_aliases);
    std::fs::write(&luaurc_path, luaurc)
        .map_err(|e| format!("Failed to write {}: {e}", luaurc_path.display()))?;
    Ok(serde_json::json!({
        "stubs_path": d_luau_path.display().to_string(),
        "luaurc_path": luaurc_path.display().to_string(),
    }))
}

/// `splax script check [<path>] [--project <dir>]` — syntax-check one file or all `.luau` scripts in project.
pub fn run_script_check_offline(
    path_opt: Option<&Path>,
    project_opt: Option<&Path>,
) -> Result<serde_json::Value, String> {
    let ctx = ProjectContext::discover(project_opt)?;
    let scripts_root = ctx
        .vfs
        .project_root()
        .map(|r| r.join(&ctx.manifest.paths.scripts))
        .unwrap_or_else(|| PathBuf::from(&ctx.manifest.paths.scripts));
    let rt = LuauRuntime::new(&scripts_root)?;
    let mut checked = Vec::new();
    let mut errors = Vec::new();
    let mut symbol_warnings = Vec::new();

    if let Some(p) = path_opt {
        let src = std::fs::read_to_string(p)
            .map_err(|e| format!("Failed to read '{}': {e}", p.display()))?;
        let label = p.display().to_string();
        match rt.check_syntax(&src, &label) {
            Ok(()) => {
                for sd in engine_script::validate_script_sdk_symbols(&src) {
                    symbol_warnings.push(serde_json::json!({
                        "file": label,
                        "line": sd.line,
                        "symbol": sd.symbol,
                        "message": sd.message,
                        "did_you_mean": sd.did_you_mean,
                    }));
                }
                checked.push(label);
            }
            Err(e) => errors.push(serde_json::json!({ "file": label, "error": e })),
        }
    } else {
        for rel in ctx.vfs.list_res_dir(&ctx.manifest.paths.scripts) {
            if rel.ends_with(".luau") || rel.ends_with(".lua") {
                match ctx.vfs.read_res_string(&rel) {
                    Ok(src) => match rt.check_syntax(&src, &rel) {
                        Ok(()) => {
                            for sd in engine_script::validate_script_sdk_symbols(&src) {
                                symbol_warnings.push(serde_json::json!({
                                    "file": rel,
                                    "line": sd.line,
                                    "symbol": sd.symbol,
                                    "message": sd.message,
                                    "did_you_mean": sd.did_you_mean,
                                }));
                            }
                            checked.push(rel);
                        }
                        Err(e) => errors.push(serde_json::json!({ "file": rel, "error": e })),
                    },
                    Err(e) => errors.push(serde_json::json!({ "file": rel, "error": e })),
                }
            }
        }
    }

    if !errors.is_empty() {
        return Err(format!("Luau syntax check failed: {}", serde_json::to_string(&errors).unwrap_or_default()));
    }
    if !symbol_warnings.is_empty() {
        return Err(format!(
            "Luau SDK contract check found {} invalid `ctx.*` reference(s): {}",
            symbol_warnings.len(),
            serde_json::to_string(&symbol_warnings).unwrap_or_default()
        ));
    }
    Ok(serde_json::json!({
        "ok": true,
        "checked_count": checked.len(),
        "files": checked,
        "symbol_warnings": symbol_warnings,
    }))
}

/// `splax script test [--project <dir>] [--scene <scene.ron>] [--frames <N>]` —
/// run all `*_test.luau` scripts (or multi-frame headless playtest on a target scene) inside sandboxed `LuauRuntime`.
pub fn run_script_test_offline(
    project_opt: Option<&Path>,
    scene_opt: Option<&Path>,
    frames: u32,
) -> Result<serde_json::Value, String> {
    engine_scene::plugins::ensure_builtin_components_registered();
    let ctx = ProjectContext::discover(project_opt)?;
    let scripts_root = ctx
        .vfs
        .project_root()
        .map(|r| r.join(&ctx.manifest.paths.scripts))
        .unwrap_or_else(|| PathBuf::from(&ctx.manifest.paths.scripts));
    let total_frames = frames.max(1);

    // If an explicit `--scene` is provided, run a multi-frame Headless Playtest on that real scene!
    if let Some(scene_path) = scene_opt {
        let doc = SceneDoc::load_from_path(scene_path)?;
        let mut world = doc.to_world_expanded(ctx.vfs.as_ref())?;
        let mut rt = LuauRuntime::new(&scripts_root)?;
        rt.set_vfs(Some(ctx.vfs.clone()), ctx.manifest.paths.scripts.clone());
        let mut all_errors = Vec::new();
        let mut log_count = 0usize;
        let dt = 1.0 / 60.0;
        for f in 0..total_frames {
            let out = rt.step_tick(&mut world, dt, f as f32 * dt, &HashSet::new(), &HashSet::new());
            log_count += out.logs.len();
            for l in out.logs {
                if l.level == engine_script::ScriptLogLevel::Error {
                    all_errors.push(format!("[frame {f}] {}: {}", l.source, l.message));
                }
            }
        }
        if !all_errors.is_empty() {
            return Err(format!(
                "Headless playtest failed on '{}' after {} frame(s) ({} error(s)): {}",
                scene_path.display(),
                total_frames,
                all_errors.len(),
                all_errors.join(" | ")
            ));
        }
        return Ok(serde_json::json!({
            "mode": "headless_playtest",
            "scene": scene_path.display().to_string(),
            "frames": total_frames,
            "entities": world.entity_count(),
            "logs_emitted": log_count,
            "failed_count": 0,
            "passed": true,
        }));
    }

    let test_files: Vec<String> = ctx
        .vfs
        .list_res_dir(&ctx.manifest.paths.scripts)
        .into_iter()
        .filter(|rel| rel.ends_with("_test.luau") || rel.ends_with("_test.lua"))
        .collect();

    let mut passed = Vec::new();
    let mut failed = Vec::new();
    let prefix = format!("{}/", ctx.manifest.paths.scripts.trim_matches('/'));

    for rel in &test_files {
        let mod_name = rel
            .strip_prefix(&prefix)
            .unwrap_or(rel)
            .trim_end_matches(".luau")
            .trim_end_matches(".lua")
            .to_string();
        let mut rt = LuauRuntime::new(&scripts_root)?;
        rt.set_vfs(Some(ctx.vfs.clone()), ctx.manifest.paths.scripts.clone());
        let mut world = GameWorld::default();
        world.spawn_blueprint(
            EntityBlueprint {
                name: "TestRunner".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &engine_ecs::components::ScriptComp {
                    script_path: mod_name.clone(),
                    enabled: true,
                    params: std::collections::BTreeMap::new(),
                },
            ),
        );
        let mut errs = Vec::new();
        let dt = 1.0 / 60.0;
        for f in 0..total_frames {
            let out = rt.step_tick(&mut world, dt, (f + 1) as f32 * dt, &HashSet::new(), &HashSet::new());
            for l in out.logs {
                if l.level == engine_script::ScriptLogLevel::Error {
                    errs.push(l.message);
                }
            }
        }
        if errs.is_empty() {
            passed.push(rel.clone());
        } else {
            failed.push(serde_json::json!({ "file": rel, "errors": errs }));
        }
    }

    if !failed.is_empty() {
        return Err(format!(
            "Luau test suite failed ({} failed, {} passed): {}",
            failed.len(),
            passed.len(),
            serde_json::to_string(&failed).unwrap_or_default()
        ));
    }
    Ok(serde_json::json!({
        "frames": total_frames,
        "passed_count": passed.len(),
        "failed_count": 0,
        "passed": passed,
    }))
}

/// `splax save inspect` / `splax save clear` — manage sandboxed `user://` save slots.
pub fn run_save_inspect(project_opt: Option<&Path>) -> Result<serde_json::Value, String> {
    let ctx = ProjectContext::discover(project_opt)?;
    let files = ctx.vfs.list_user("user://");
    Ok(serde_json::json!({
        "project": ctx.manifest.name,
        "user_root": ctx.vfs.user_data_root().display().to_string(),
        "file_count": files.len(),
        "files": files,
    }))
}

pub fn run_save_clear(
    project_opt: Option<&Path>,
    key_opt: Option<&str>,
    clear_all: bool,
) -> Result<serde_json::Value, String> {
    if key_opt.is_none() && !clear_all {
        return Err("Specify `--key <file>` or `--all` to clear persistent `user://` save files".to_string());
    }
    let ctx = ProjectContext::discover(project_opt)?;
    let mut deleted = Vec::new();
    if let Some(key) = key_opt {
        let uri = if key.starts_with("user://") {
            key.to_string()
        } else {
            format!("user://{key}")
        };
        if ctx.vfs.delete_user(&uri)? {
            deleted.push(uri);
        }
    } else if clear_all {
        for f in ctx.vfs.list_user("user://") {
            let uri = format!("user://{f}");
            if matches!(ctx.vfs.delete_user(&uri), Ok(true)) {
                deleted.push(uri);
            }
        }
    }
    Ok(serde_json::json!({
        "deleted_count": deleted.len(),
        "deleted": deleted,
    }))
}

/// Offline `splax prefab inspect <path>`
pub fn run_prefab_inspect(path: &Path) -> Result<serde_json::Value, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("Failed to read prefab '{}': {e}", path.display()))?;
    let bp: EntityBlueprint = serde_json::from_str(&text)
        .or_else(|_| ron::from_str(&text))
        .map_err(|e| format!("Failed to parse prefab '{}': {e}", path.display()))?;
    let comp_keys: Vec<&String> = bp.components.keys().collect();
    Ok(serde_json::json!({
        "path": path.display().to_string(),
        "name": bp.name,
        "active": bp.active,
        "tags": bp.tags,
        "transform": bp.transform,
        "components": comp_keys,
    }))
}

/// Offline `splax ui inspect` / `click` / `set-text` on a SceneDoc file.
pub fn run_ui_inspect_offline(
    world: &GameWorld,
    entity_opt: Option<u64>,
) -> serde_json::Value {
    inspect_world_ui(world, entity_opt.map(EntityId))
}

pub fn run_ui_click_offline(world: &GameWorld, node_id: &str) -> Result<serde_json::Value, String> {
    let ev = find_clickable_ui_node(world, node_id)?;
    Ok(serde_json::json!({
        "clicked": ev.node_id,
        "canvas_entity": ev.canvas_entity,
        "event_name": ev.event_name,
    }))
}

pub fn run_ui_set_text_offline(
    world: &mut GameWorld,
    node_id: &str,
    text: &str,
) -> Result<serde_json::Value, String> {
    let cid = set_world_ui_text(world, node_id, text)?;
    Ok(serde_json::json!({
        "canvas_entity": cid.0,
        "node_id": node_id,
        "text": text,
    }))
}

/// Offline `splax scene new <out>`
pub fn run_scene_new_offline(name: &str, out: &Path) -> Result<serde_json::Value, String> {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut st = engine_command::bus::EngineState::new_default();
    st.world.meta.name = name.to_string();
    let doc = SceneDoc::from_world_with_settings(
        &st.world,
        Some(st.settings),
        Some(st.camera),
    );
    let is_json = out
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("json"))
        .unwrap_or(false);
    if is_json {
        doc.save_json(out)?;
    } else {
        doc.save_ron(out)?;
    }
    Ok(serde_json::json!({
        "created": out.display().to_string(),
        "scene": name,
        "schema_version": doc.schema_version,
        "entity_count": doc.entities.len(),
    }))
}

struct CliVfsByteSource(Arc<dyn Vfs>);

impl AssetByteSource for CliVfsByteSource {
    fn read_bytes(&self, uri: &str) -> Result<Vec<u8>, String> {
        self.0.read_res_bytes(uri)
    }

    fn exists(&self, uri: &str) -> bool {
        self.0.exists_res(uri)
    }
}

fn sanitize_bake_stem(raw: &str) -> String {
    let out: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.trim_matches('_').is_empty() {
        "group".to_string()
    } else {
        out
    }
}

fn asset_ext_for_format(fmt: AssetFormat) -> &'static str {
    match fmt {
        AssetFormat::Spz => "spz",
        AssetFormat::CompressedPly => "compressed.ply",
        AssetFormat::Ply => "ply",
        AssetFormat::DotSplat => "splat",
        AssetFormat::InkRaw => "bin",
        AssetFormat::SpxgV2 => "spxg2",
        AssetFormat::Glb => "glb",
        AssetFormat::Gltf => "gltf",
        AssetFormat::Obj => "obj",
        AssetFormat::Stl => "stl",
        AssetFormat::Skp => "skp",
        AssetFormat::Vox => "vox",
    }
}

/// Offline `splax scene build-hlod` — partitions eligible static entities into spatial XZ cells,
/// bakes multi-tier `.spxg2` HLOD proxies via Moment-Matched Gaussian Mixture + Toksvig roughness,
/// emits `manifest.hlod.ron`, and optionally writes an updated scene `.ron` referencing the manifest.
#[allow(clippy::too_many_arguments)]
pub fn run_scene_build_hlod_offline(
    project_dir_opt: Option<&Path>,
    scene: &str,
    out_dir: &Path,
    cell_size: f32,
    switch_distance: f32,
    target_splats: u32,
    layer_count: u8,
    min_entities: usize,
    out_scene_opt: Option<&Path>,
    res: Option<f32>,
    incremental: bool,
    refine_iters: u32,
) -> Result<serde_json::Value, String> {
    engine_scene::plugins::ensure_builtin_components_registered();
    let ctx_opt = ProjectContext::discover(project_dir_opt).ok();
    let mut doc = if scene.starts_with("res://") {
        let ctx = ctx_opt
            .as_ref()
            .ok_or_else(|| format!("Cannot resolve '{scene}' without a project context"))?;
        SceneDoc::load_from_vfs(ctx.vfs.as_ref(), scene)?
    } else {
        SceneDoc::load_from_path(Path::new(scene))?
    };

    let mut world = doc.to_world();
    let mut assets = AssetServer::new();
    let project_root = ctx_opt
        .as_ref()
        .and_then(|ctx| ctx.vfs.project_root().map(|p| p.to_path_buf()));
    let resolved_out_dir = if let Some(ref ctx) = ctx_opt {
        let _ = expand_prefab_refs_in_world(&mut world, ctx.vfs.as_ref());
        assets.set_base_dir(project_root.clone());
        assets.set_byte_source(Some(Arc::new(CliVfsByteSource(Arc::clone(&ctx.vfs)))));
        if out_dir.is_relative() {
            if let Some(ref root) = project_root {
                root.join(out_dir)
            } else {
                out_dir.to_path_buf()
            }
        } else {
            out_dir.to_path_buf()
        }
    } else {
        out_dir.to_path_buf()
    };

    let uri_prefix = if let Some(ref root) = project_root {
        resolved_out_dir
            .strip_prefix(root)
            .ok()
            .map(|rel| format!("res://{}", rel.to_string_lossy().replace('\\', "/")))
            .unwrap_or_else(|| resolved_out_dir.to_string_lossy().replace('\\', "/"))
    } else {
        resolved_out_dir.to_string_lossy().replace('\\', "/")
    };

    let mut layers = vec![engine_scene::hlod::HlodLayerConfig {
        name: "hlod0".to_string(),
        tier: 1,
        cell_size: cell_size.max(4.0),
        switch_distance: switch_distance.max(5.0),
        fade_width: (switch_distance * 0.1).clamp(2.0, 32.0),
        target_splats_per_cell: target_splats.clamp(256, 65_536),
        cast_shadows: true,
        contribute_gi: true,
    }];
    if layer_count >= 2 {
        layers.push(engine_scene::hlod::HlodLayerConfig {
            name: "hlod1".to_string(),
            tier: 2,
            cell_size: (cell_size * 4.0).max(16.0),
            switch_distance: (switch_distance * 2.8).max(switch_distance + 20.0),
            fade_width: (switch_distance * 0.2).clamp(4.0, 48.0),
            target_splats_per_cell: (target_splats / 2).clamp(256, 32_768),
            cast_shadows: false,
            contribute_gi: false,
        });
    }

    let cfg = engine_scene::hlod::HlodBuildConfig {
        layers,
        min_entities_per_cell: min_entities.max(1),
        bake_resolution: res,
        incremental,
        refine_iters,
    };

    let (manifest, report) = engine_scene::hlod::build_scene_hlod(
        &world,
        &mut assets,
        &resolved_out_dir,
        &uri_prefix,
        &cfg,
    )?;

    let built_set: std::collections::HashSet<&str> =
        report.built_cell_ids.iter().map(|s| s.as_str()).collect();
    let mut refined_cells = 0usize;
    if refine_iters > 0 && !built_set.is_empty() {
        if let Ok(gpu) = engine_gpu::context::GpuContext::new_headless() {
            let assembled = assemble_scene_instances(&world, &mut assets, res);
            for cell in &manifest.cells {
                // Skip incrementally reused cache-hit cells so repeated builds never re-optimize or overwrite!
                if !built_set.contains(cell.cell_id.as_str()) {
                    continue;
                }
                let file_name = cell
                    .proxy_uri
                    .rsplit('/')
                    .next()
                    .unwrap_or(&cell.proxy_uri);
                let proxy_path = resolved_out_dir.join(file_name);
                let Ok(raw_bytes) = std::fs::read(&proxy_path) else {
                    continue;
                };
                let Ok(mut proxy_wb) =
                    engine_assets::spxg_v2::decode_spxg_v2_full_leaf_world(&cell.cell_id, &raw_bytes)
                else {
                    continue;
                };
                if proxy_wb.splats.is_empty() {
                    continue;
                }
                let origin = Vec3::from(cell.origin);
                let mut src_local_splats: Vec<SplatGpu> = Vec::new();
                for &src_eid in &cell.source_entity_ids {
                    let Some(&iid) = assembled.entity_to_instance.get(&src_eid) else {
                        continue;
                    };
                    let Some(inst) = assembled.instances.get(iid as usize) else {
                        continue;
                    };
                    let model = Mat4::from_cols_array_2d(&inst.model);
                    let inst_oct12 =
                        (inst.entity_id_flags[2] & engine_splat::types::INSTANCE_FLAG_OCT12_NORMALS) != 0;
                    for (&sp, &owner) in assembled
                        .local_splats
                        .iter()
                        .zip(assembled.splat_instance_ids.iter())
                    {
                        if owner == iid {
                            let mut ws = sp.transformed_ex(model, inst_oct12);
                            ws.pos_density[0] -= origin.x;
                            ws.pos_density[1] -= origin.y;
                            ws.pos_density[2] -= origin.z;
                            src_local_splats.push(ws);
                        }
                    }
                }
                if src_local_splats.is_empty() {
                    continue;
                }
                let cams = engine_fit::build_orbit_refinement_cameras(&src_local_splats, 6);
                let bg = [0.05, 0.06, 0.08];
                if let Ok(ref_views) = engine_fit::render_reference_views_from_splats(
                    &gpu.device,
                    &gpu.queue,
                    &src_local_splats,
                    &cams,
                    128,
                    128,
                    bg,
                ) {
                    if let Ok((polished, _rep)) = engine_fit::refine_proxy_splats_against_views_ex(
                        &gpu.device,
                        &gpu.queue,
                        &ref_views,
                        &proxy_wb.splats,
                        refine_iters,
                        bg,
                        proxy_wb.oct12_normals,
                    ) {
                        if polished.len() == proxy_wb.splats.len() {
                            proxy_wb.splats = polished;
                            let lod_cfg = if cell.tier >= 2 {
                                engine_splat::chunk_lod::ChunkLodConfig {
                                    max_levels: 1,
                                    ..Default::default()
                                }
                            } else {
                                engine_splat::chunk_lod::ChunkLodConfig::default()
                            };
                            if engine_assets::spxg_v2::save_spxg_v2(&proxy_path, &proxy_wb, lod_cfg)
                                .is_ok()
                            {
                                refined_cells += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    let saved_scene = if let Some(out_scene) = out_scene_opt {
        doc.hlod_manifest_uri = Some(report.manifest_uri.clone());
        let out_p = if out_scene.is_relative() {
            if let Some(ref root) = project_root {
                root.join(out_scene)
            } else {
                out_scene.to_path_buf()
            }
        } else {
            out_scene.to_path_buf()
        };
        if out_p
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            doc.save_json(&out_p)?;
        } else {
            doc.save_ron(&out_p)?;
        }
        Some(out_p.to_string_lossy().to_string())
    } else {
        None
    };

    Ok(serde_json::json!({
        "ok": true,
        "report": report,
        "refined_cells": refined_cells,
        "out_dir": resolved_out_dir.to_string_lossy(),
        "saved_scene": saved_scene,
    }))
}

/// Offline `splax scene bake-splats` — bakes SDF/CSG entities into compressed `.spz`/`.splat`/`.ply`
/// assets and writes a lightweight baked `.ron` scene replacing baked SDFs with `SplatAssetRefComp`.
pub fn run_scene_bake_splats_offline(
    project_dir_opt: Option<&Path>,
    scene: &str,
    out_dir: &Path,
    format: &str,
    group_by: &str,
    out_scene_opt: Option<&Path>,
    res: Option<f32>,
) -> Result<serde_json::Value, String> {
    engine_scene::plugins::ensure_builtin_components_registered();
    let fmt = AssetFormat::from_str_name(format).ok_or_else(|| {
        format!("Unknown --format '{format}' (expected spz, splat, ply, or compressed.ply)")
    })?;
    let ctx_opt = ProjectContext::discover(project_dir_opt).ok();
    let doc = if scene.starts_with("res://") {
        let ctx = ctx_opt
            .as_ref()
            .ok_or_else(|| format!("Cannot resolve '{scene}' without a project context"))?;
        SceneDoc::load_from_vfs(ctx.vfs.as_ref(), scene)?
    } else {
        SceneDoc::load_from_path(Path::new(scene))?
    };

    let mut world = doc.to_world();
    let mut assets = AssetServer::new();
    if let Some(ref ctx) = ctx_opt {
        let _ = expand_prefab_refs_in_world(&mut world, ctx.vfs.as_ref());
        assets.set_base_dir(ctx.vfs.project_root().map(|p| p.to_path_buf()));
        assets.set_byte_source(Some(Arc::new(CliVfsByteSource(Arc::clone(&ctx.vfs)))));
    }

    let assembled = assemble_scene_instances(&world, &mut assets, res);
    let mut inst_splats: BTreeMap<u32, Vec<SplatGpu>> = BTreeMap::new();
    for (sp, &iid) in assembled
        .local_splats
        .iter()
        .zip(assembled.splat_instance_ids.iter())
    {
        inst_splats.entry(iid).or_default().push(*sp);
    }

    let mut baked_ids: HashSet<EntityId> = HashSet::new();
    struct BakedGroup {
        splats: Vec<SplatGpu>,
        bp: Option<EntityBlueprint>,
        palette: Vec<engine_splat::PixelMaterialComp>,
        mat_slots: Vec<u16>,
    }
    let mut grouped_splats: BTreeMap<String, BakedGroup> = BTreeMap::new();
    let group_mode = group_by.trim().to_ascii_lowercase();

    for &eid in world.entity_ids() {
        let Some(he) = world.hecs_entity(eid) else {
            continue;
        };
        let is_sdf_or_csg = world.ecs.get::<&ProceduralSdfComp>(he).is_ok()
            || world.ecs.get::<&CsgGroupComp>(he).is_ok();
        let has_asset_ref = world.ecs.get::<&SplatAssetRefComp>(he).is_ok();
        if !is_sdf_or_csg || has_asset_ref {
            continue;
        }
        let Some(&inst_idx) = assembled.entity_to_instance.get(&eid) else {
            continue;
        };
        let Some(splats) = inst_splats.get(&inst_idx) else {
            continue;
        };
        if splats.is_empty() {
            continue;
        }
        baked_ids.insert(eid);

        let ent_mat = world
            .ecs
            .get::<&engine_splat::PixelMaterialComp>(he)
            .map(|m| (*m).clone())
            .unwrap_or_default();

        let mut bp = world.export_blueprint(eid).unwrap_or_default();
        if group_mode == "entity" {
            let key = format!("{}_{}", sanitize_bake_stem(&bp.name), eid.0);
            grouped_splats.insert(
                key,
                BakedGroup {
                    splats: splats.clone(),
                    bp: Some(bp),
                    palette: vec![ent_mat],
                    mat_slots: vec![0u16; splats.len()],
                },
            );
        } else {
            let model = Mat4::from_cols_array_2d(&assembled.instances[inst_idx as usize].model);
            let world_splats: Vec<SplatGpu> =
                splats.iter().map(|s| s.transformed(model)).collect();
            let key = if group_mode == "all" {
                "baked_scene".to_string()
            } else {
                let first_tag = world
                    .ecs
                    .get::<&Tags>(he)
                    .ok()
                    .and_then(|t| t.0.first().cloned())
                    .unwrap_or_else(|| "default".to_string());
                sanitize_bake_stem(&first_tag)
            };
            let entry = grouped_splats
                .entry(key.clone())
                .or_insert_with(|| BakedGroup {
                    splats: Vec::new(),
                    bp: None,
                    palette: Vec::new(),
                    mat_slots: Vec::new(),
                });
            let slot_idx = if let Some(pos) = entry.palette.iter().position(|p| p == &ent_mat) {
                pos.min(2047) as u16
            } else {
                let idx = entry.palette.len().min(2047);
                if entry.palette.len() < 2048 {
                    entry.palette.push(ent_mat);
                }
                idx as u16
            };
            entry.mat_slots.resize(entry.mat_slots.len() + world_splats.len(), slot_idx);
            entry.splats.extend(world_splats);
            if entry.bp.is_none() {
                bp.name = format!("Baked_{key}");
                bp.transform = Default::default();
                entry.bp = Some(bp);
            }
        }
    }

    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed to create '{}': {e}", out_dir.display()))?;
    let abs_out_dir = out_dir
        .canonicalize()
        .unwrap_or_else(|_| out_dir.to_path_buf());
    let proj_root_canon = ctx_opt
        .as_ref()
        .and_then(|c| c.vfs.project_root())
        .and_then(|r| r.canonicalize().ok());
    let ext = asset_ext_for_format(fmt);
    let mut base_export_opts = AssetExportOptions::default();
    base_export_opts.format = fmt;

    let mut exported_files = Vec::new();
    let mut replacement_entities = Vec::new();
    let mut total_splats_baked = 0usize;

    for (key, group) in grouped_splats {
        let out_file = out_dir.join(format!("{key}.{ext}"));
        let multi_mat = group.palette.len() > 1 && group.mat_slots.len() == group.splats.len();
        let mut export_opts = base_export_opts.clone();
        if multi_mat {
            // Preserve exact splat order so `<file>.matslot.bin` aligns 1:1 with splat indices.
            export_opts.morton_sort = false;
        }
        export_splats_to_path(&out_file, &group.splats, &export_opts)?;
        if multi_mat {
            let sidecar_path = out_dir.join(format!("{key}.{ext}.matslot.bin"));
            let mut slot_bytes = Vec::with_capacity(group.mat_slots.len() * 2);
            for slot in &group.mat_slots {
                slot_bytes.extend_from_slice(&slot.to_le_bytes());
            }
            std::fs::write(&sidecar_path, &slot_bytes)
                .map_err(|e| format!("Failed to write '{}': {e}", sidecar_path.display()))?;
        }
        total_splats_baked += group.splats.len();

        let abs_file = abs_out_dir.join(format!("{key}.{ext}"));
        let source_uri = if let Some(ref root_c) = proj_root_canon {
            if let Ok(rel) = abs_file.strip_prefix(root_c) {
                format!("res://{}", rel.to_string_lossy().replace('\\', "/"))
            } else {
                out_file.to_string_lossy().replace('\\', "/")
            }
        } else {
            out_file.to_string_lossy().replace('\\', "/")
        };

        let palette_count = group.palette.len();
        let mut bp = group.bp.unwrap_or_default();
        bp.components.remove("procedural_sdf");
        bp.components.remove("sdf");
        bp.components.remove("csg_group");
        if multi_mat {
            bp.components.remove("material");
            bp.components.insert(
                "material_palette".to_string(),
                serde_json::to_value(engine_splat::MaterialPaletteComp {
                    entries: group.palette,
                })
                .map_err(|e| format!("Serialize MaterialPaletteComp: {e}"))?,
            );
        }
        bp.components.insert(
            "splat_asset_ref".to_string(),
            serde_json::to_value(SplatAssetRefComp {
                source_uri: Some(source_uri.clone()),
                stylize_pixel: true,
                ..Default::default()
            })
            .map_err(|e| format!("Serialize SplatAssetRefComp: {e}"))?,
        );
        replacement_entities.push(bp);
        exported_files.push(serde_json::json!({
            "group": key,
            "path": out_file.display().to_string(),
            "source_uri": source_uri,
            "splats": group.splats.len(),
            "materials": palette_count,
        }));
    }

    let mut new_entities: Vec<EntityBlueprint> = world
        .export_all_blueprints()
        .into_iter()
        .filter(|bp| !bp.id.is_some_and(|id| baked_ids.contains(&id)))
        .collect();
    new_entities.extend(replacement_entities);

    let mut baked_doc = doc;
    baked_doc.entities = new_entities;
    let out_scene_path = out_scene_opt
        .map(PathBuf::from)
        .unwrap_or_else(|| out_dir.join("baked_scene.ron"));
    baked_doc.save_ron(&out_scene_path)?;

    Ok(serde_json::json!({
        "baked_sdf_entities": baked_ids.len(),
        "exported_groups": exported_files,
        "total_splats_baked": total_splats_baked,
        "out_scene": out_scene_path.display().to_string(),
        "format": format,
        "group_by": group_by,
    }))
}

/// Offline `splax asset bake-script` — runs a Luau script's `on_ready` headlessly on a stub
/// `DynamicSplatComp` entity and exports all `ctx.splat.update_range` points to `.spz`/`.splat`/`.ply`.
pub fn run_asset_bake_script_offline(
    project_dir_opt: Option<&Path>,
    script: &str,
    out: &Path,
    entity_capacity: u32,
) -> Result<serde_json::Value, String> {
    engine_scene::plugins::ensure_builtin_components_registered();
    let fmt = AssetFormat::from_path(out).ok_or_else(|| {
        format!(
            "Cannot infer export format from '{}'; use .spz, .splat, .ply, or .compressed.ply",
            out.display()
        )
    })?;

    let ctx_opt = ProjectContext::discover(project_dir_opt).ok();
    let script_path_obj = Path::new(script);
    let (mut rt, script_mod) = if script_path_obj.is_file() {
        let abs = script_path_obj
            .canonicalize()
            .unwrap_or_else(|_| script_path_obj.to_path_buf());
        let parent = abs
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let stem = abs
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("bake")
            .to_string();
        (LuauRuntime::new(&parent)?, stem)
    } else if let Some(ref ctx) = ctx_opt {
        let root = ctx
            .vfs
            .project_root()
            .map(|r| r.join(&ctx.manifest.paths.scripts))
            .unwrap_or_else(|| PathBuf::from(&ctx.manifest.paths.scripts));
        let mut r = LuauRuntime::new(&root)?;
        r.set_vfs(Some(Arc::clone(&ctx.vfs)), ctx.manifest.paths.scripts.clone());
        (r, script.to_string())
    } else {
        return Err(format!("Script '{script}' not found on disk or in project"));
    };

    let cap = entity_capacity.max(1);
    let mut world = GameWorld::new(SceneMeta::default());
    let eid = world.spawn_blueprint(
        EntityBlueprint {
            name: "ScriptBakeStub".to_string(),
            ..Default::default()
        }
        .with_comp(
            "dynamic_splat",
            &DynamicSplatComp {
                capacity: cap,
                initial_uri: None,
                enabled: true,
            },
        )
        .with_comp(
            "script",
            &ScriptComp {
                script_path: script_mod.clone(),
                enabled: true,
                params: BTreeMap::new(),
            },
        ),
    );

    let step_out = rt.step_tick(
        &mut world,
        1.0 / 60.0,
        0.0,
        &HashSet::new(),
        &HashSet::new(),
    );

    let placeholder = SplatGpu::new(
        Vec3::ZERO,
        0.0,
        [0.0001, 0.0, 0.0, 0.0001, 0.0, 0.0001],
        [0, 0, 0],
        0,
        0,
        FootprintShape::default(),
        0,
        Vec3::Y,
        AnimMode::Static,
        0.0,
        0.0,
        0.0,
    );
    let mut buffer: Vec<SplatGpu> = Vec::new();
    for patch in &step_out.splat_patches {
        if patch.entity.0 != 0 && patch.entity != eid {
            continue;
        }
        let start = patch.offset as usize;
        let needed = start.saturating_add(patch.splats.len()).min(cap as usize);
        if buffer.len() < needed {
            buffer.resize(needed, placeholder);
        }
        for (i, pt) in patch.splats.iter().enumerate() {
            let dst = start + i;
            if dst >= cap as usize {
                break;
            }
            let sx = pt.scale[0].max(1e-4);
            let sy = pt.scale[1].max(1e-4);
            let sz = pt.scale[2].max(1e-4);
            let cov = if let Some(r) = pt.rot {
                let q_raw = Quat::from_xyzw(r[0], r[1], r[2], r[3]);
                let q = if q_raw.length_squared() > 1e-8 {
                    q_raw.normalize()
                } else {
                    Quat::IDENTITY
                };
                let rot_m = Mat3::from_quat(q);
                let m0 = rot_m.x_axis * sx;
                let m1 = rot_m.y_axis * sy;
                let m2 = rot_m.z_axis * sz;
                let r0 = Vec3::new(m0.x, m1.x, m2.x);
                let r1 = Vec3::new(m0.y, m1.y, m2.y);
                let r2 = Vec3::new(m0.z, m1.z, m2.z);
                [
                    r0.dot(r0),
                    r0.dot(r1),
                    r0.dot(r2),
                    r1.dot(r1),
                    r1.dot(r2),
                    r2.dot(r2),
                ]
            } else {
                [sx * sx, 0.0, 0.0, sy * sy, 0.0, sz * sz]
            };
            let fp = pt
                .footprint
                .and_then(|idx| FootprintShape::ALL.get(idx as usize).copied())
                .unwrap_or_default();
            let ramp = pt.ramp_id.unwrap_or(0).min(255) as u8;
            let kind_id = pt.outline_group_id.unwrap_or(0).min(u16::MAX as u32) as u16;
            buffer[dst] = SplatGpu::new(
                Vec3::from(pt.pos),
                pt.opacity,
                cov,
                pt.color,
                ramp,
                kind_id,
                fp,
                0,
                Vec3::from(pt.normal),
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            );
        }
    }
    let exported: Vec<SplatGpu> = buffer
        .into_iter()
        .filter(|s| s.pos_density[3] > 0.0)
        .collect();
    if exported.is_empty() {
        return Err(format!(
            "Script '{script_mod}' emitted 0 dynamic splats in on_ready"
        ));
    }

    let mut export_opts = AssetExportOptions::default();
    export_opts.format = fmt;
    export_splats_to_path(out, &exported, &export_opts)?;

    Ok(serde_json::json!({
        "script": script_mod,
        "out": out.display().to_string(),
        "splats_exported": exported.len(),
        "format": format!("{fmt:?}"),
    }))
}
