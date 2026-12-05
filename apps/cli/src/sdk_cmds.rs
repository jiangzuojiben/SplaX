//! Phase 3 Closed-Source SDK CLI Subcommands (Live & Offline Parity):
//! - `splax script {check, test, run, types, reload, logs}`
//! - `splax ui {inspect, click, set-text}`
//! - `splax input {key-down, key-up, tap, mouse-move, click, action}`
//! - `splax prefab {create, instantiate, inspect}`
//! - `splax save {inspect, clear}`
//! - `splax scene {new, load, save, presets}`
//! - `splax rpc discover` (OpenRPC 1.3.2!)

use engine_ecs::components::EntityId;
use engine_ecs::world::{EntityBlueprint, GameWorld};
use engine_runtime::ui_bridge::{find_clickable_ui_node, inspect_world_ui, set_world_ui_text};
use engine_scene::scene_doc::SceneDoc;
use engine_script::{LuauRuntime, generate_luau_type_stubs, generate_luaurc_json};
use engine_vfs::ProjectContext;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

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

    if let Some(p) = path_opt {
        let src = std::fs::read_to_string(p)
            .map_err(|e| format!("Failed to read '{}': {e}", p.display()))?;
        let label = p.display().to_string();
        match rt.check_syntax(&src, &label) {
            Ok(()) => checked.push(label),
            Err(e) => errors.push(serde_json::json!({ "file": label, "error": e })),
        }
    } else {
        for rel in ctx.vfs.list_res_dir(&ctx.manifest.paths.scripts) {
            if rel.ends_with(".luau") || rel.ends_with(".lua") {
                match ctx.vfs.read_res_string(&rel) {
                    Ok(src) => match rt.check_syntax(&src, &rel) {
                        Ok(()) => checked.push(rel),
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
    Ok(serde_json::json!({
        "ok": true,
        "checked_count": checked.len(),
        "files": checked,
    }))
}

/// `splax script test [--project <dir>]` — run all `*_test.luau` scripts inside sandboxed headless `LuauRuntime`!
pub fn run_script_test_offline(project_opt: Option<&Path>) -> Result<serde_json::Value, String> {
    engine_scene::plugins::ensure_builtin_components_registered();
    let ctx = ProjectContext::discover(project_opt)?;
    let scripts_root = ctx
        .vfs
        .project_root()
        .map(|r| r.join(&ctx.manifest.paths.scripts))
        .unwrap_or_else(|| PathBuf::from(&ctx.manifest.paths.scripts));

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
        let out = rt.step_tick(&mut world, 1.0 / 60.0, 0.016, &HashSet::new(), &HashSet::new());
        let errs: Vec<String> = out
            .logs
            .iter()
            .filter(|l| l.level == engine_script::ScriptLogLevel::Error)
            .map(|l| l.message.clone())
            .collect();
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
