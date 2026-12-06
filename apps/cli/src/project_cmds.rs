//! Closed-Source Game Project Toolchain Commands (`splax init`, `splax doctor`, `splax pack`, `splax run`, `splax studio`).

use clap::ValueEnum;
use engine_ecs::components::{CameraComp, DirectionalLightComp, ScriptComp, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_scene::scene_doc::SceneDoc;
use engine_script::{LuauRuntime, generate_luau_type_stubs, generate_luaurc_json};
use engine_splat::sdf::SdfShape;
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_ui::{UiAnchor, UiCanvasComp, UiNode};
use engine_vfs::{
    PROJECT_MANIFEST_FILENAME, ProjectContext, ProjectManifest, pack_directory_to_splaxpak,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Copy, Clone, Debug, ValueEnum, PartialEq, Eq)]
pub enum InitTemplate {
    Blank,
    ActionRpg,
    Topdown,
}

/// `splax init <name> [--dir <path>] [--template blank|action-rpg|topdown]`
pub fn run_init(
    name: &str,
    dir_opt: Option<&Path>,
    template: InitTemplate,
) -> Result<serde_json::Value, String> {
    if name.trim().is_empty() {
        return Err("Project name must not be empty".to_string());
    }
    engine_scene::plugins::ensure_builtin_components_registered();

    let project_dir = dir_opt
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(name));
    for sub in [
        "scenes",
        "prefabs",
        "scripts/autoloads",
        "scripts/behaviors",
        "assets",
        "audio",
        "data",
        "plugins",
        ".splax/types",
    ] {
        std::fs::create_dir_all(project_dir.join(sub))
            .map_err(|e| format!("Failed to create '{sub}': {e}"))?;
    }

    // 1. Write `splax.project.ron` & default `export_presets.ron`
    let mut manifest = ProjectManifest::default();
    manifest.name = name.to_string();
    manifest.window.title = name.to_string();
    manifest.startup_scene = "res://scenes/main.ron".to_string();
    manifest.scripts.autoloads = vec!["autoloads/game_manager".to_string()];
    manifest.save_ron(&project_dir.join(PROJECT_MANIFEST_FILENAME))?;

    let mut export_presets = engine_vfs::ExportPresetsFile::default();
    export_presets.common.app_name = Some(name.to_string());
    export_presets.common.app_id = Some(export_presets.resolved_app_id(name));
    export_presets.save_ron(&project_dir.join(engine_vfs::EXPORT_PRESETS_FILENAME))?;

    // 2. Write auto-generated Luau type stubs (`splax.d.luau`) & `.luaurc`
    let d_luau = generate_luau_type_stubs();
    std::fs::write(project_dir.join(".splax/types/splax.d.luau"), &d_luau)
        .map_err(|e| format!("Failed to write splax.d.luau: {e}"))?;
    let luaurc = generate_luaurc_json(&manifest.paths.scripts, &manifest.scripts.require_aliases);
    std::fs::write(project_dir.join(".luaurc"), &luaurc)
        .map_err(|e| format!("Failed to write .luaurc: {e}"))?;

    // 3. Write Godot-style Autoload Singleton (`scripts/autoloads/game_manager.luau`)
    std::fs::write(
        project_dir.join("scripts/autoloads/game_manager.luau"),
        r#"-- Godot-style Project Autoload Singleton (persists across `ctx.scene.load(...)`)
local GameManager = {}

function GameManager.on_ready(ctx, self)
    ctx.game_state.score = ctx.game_state.score or 0
    ctx.game_state.level = ctx.game_state.level or 1
    ctx.bus.on("score.add", function(payload, c)
        c.game_state.score = (c.game_state.score or 0) + (payload.amount or 10)
        c.ui.set_text("score_label", "SCORE: " .. tostring(c.game_state.score))
    end)
    ctx.log("GameManager autoload ready")
end

function GameManager.on_scene_loaded(ctx, self, uri)
    ctx.ui.set_text("score_label", "SCORE: " .. tostring(ctx.game_state.score or 0))
    ctx.log("Loaded scene: " .. tostring(uri))
end

return GameManager
"#,
    )
    .map_err(|e| format!("Failed to write game_manager.luau: {e}"))?;

    // 4. Write Starter Player Behavior (`scripts/behaviors/player.luau`)
    let player_luau = match template {
        InitTemplate::Blank => {
            r#"local Player = {}

function Player.on_ready(ctx, self)
    self.elapsed = 0
    ctx.log("Player ready on #" .. tostring(ctx.owner))
end

function Player.on_physics_tick(ctx, self, dt)
    self.elapsed = (self.elapsed or 0) + dt
end

return Player
"#
        }
        InitTemplate::ActionRpg | InitTemplate::Topdown => {
            r#"local Player = {}

function Player.on_ready(ctx, self)
    self.hp = 100
    self.max_hp = 100
    ctx.ui.set_progress("hp_bar", self.hp / self.max_hp)
    ctx.log("Hero ready on #" .. tostring(ctx.owner))
end

function Player.on_physics_tick(ctx, self, dt)
    local ax = ctx.input.action_axis("move_left", "move_right")
    local az = ctx.input.action_axis("move_forward", "move_back")
    if math.abs(ax) > 0.01 or math.abs(az) > 0.01 then
        ctx.world.translate(ctx.owner, { ax * 3.5 * dt, 0, az * 3.5 * dt })
    end
    if ctx.input.action_just_pressed("interact") or ctx.ui.was_clicked("boost_btn") then
        ctx.bus.emit("score.add", { amount = 25 })
        ctx.world.spawn_prefab("res://prefabs/coin.prefab.ron", {
            pos = { 1.6, 0.75, 0.0 },
        })
    end
end

return Player
"#
        }
    };
    std::fs::write(project_dir.join("scripts/behaviors/player.luau"), player_luau)
        .map_err(|e| format!("Failed to write player.luau: {e}"))?;

    // 5. Write Starter Prefab (`prefabs/coin.prefab.ron`)
    let coin_bp = EntityBlueprint {
        name: "GoldCoin".to_string(),
        transform: Transform {
            pos: [0.0, 0.65, 0.0],
            ..Default::default()
        },
        ..Default::default()
    }
    .with_comp(
        "sdf",
        &ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.28 },
            ..Default::default()
        },
    )
    .with_comp(
        "material",
        &PixelMaterialComp {
            color: [255, 212, 64],
            metallic: 0.9,
            roughness: 0.2,
            ..Default::default()
        },
    );
    let coin_ron = ron::ser::to_string_pretty(&coin_bp, ron::ser::PrettyConfig::default())
        .map_err(|e| format!("Failed to serialize coin prefab: {e}"))?;
    std::fs::write(project_dir.join("prefabs/coin.prefab.ron"), coin_ron)
        .map_err(|e| format!("Failed to write coin.prefab.ron: {e}"))?;

    // 6. Write Starter Data Table (`data/config.json`)
    std::fs::write(
        project_dir.join("data/config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "project": name,
            "template": format!("{template:?}"),
            "starting_hp": 100
        }))
        .unwrap(),
    )
    .map_err(|e| format!("Failed to write data/config.json: {e}"))?;

    // 7. Write Starter Scene (`scenes/main.ron`, Schema v1)
    let mut world = GameWorld::new(SceneMeta {
        name: format!("{name} — Main Scene"),
        default_res: 0.12,
        background: [0.09, 0.12, 0.20],
        ..Default::default()
    });
    world.spawn_blueprint(
        EntityBlueprint {
            name: "SunLight".into(),
            transform: Transform {
                rot_deg: [-42.0, 32.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("directional_light", &DirectionalLightComp::default()),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "MainCamera".into(),
            transform: Transform {
                pos: if template == InitTemplate::Topdown {
                    [0.0, 7.5, 5.5]
                } else {
                    [0.0, 3.0, 7.0]
                },
                rot_deg: if template == InitTemplate::Topdown {
                    [-52.0, 0.0, 0.0]
                } else {
                    [-18.0, 0.0, 0.0]
                },
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("camera", &CameraComp::default()),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "GroundFloor".into(),
            transform: Transform {
                pos: [0.0, -0.25, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [4.5, 0.25, 4.5],
                    radius: 0.05,
                },
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [72, 92, 118],
                ..Default::default()
            },
        ),
    );
    let hero_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "Hero".into(),
            transform: Transform {
                pos: [0.0, 0.65, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    radius: 0.32,
                    half_height: 0.45,
                },
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [84, 196, 255],
                ..Default::default()
            },
        )
        .with_comp(
            "script",
            &ScriptComp {
                script_path: "behaviors/player".into(),
                enabled: true,
                params: BTreeMap::new(),
            },
        ),
    );

    let mut hud = UiCanvasComp::default();
    let mut top_panel = UiNode::panel("hud_panel", UiAnchor::TopLeft, [10.0, 10.0], [184.0, 62.0]);
    top_panel.bg_color = [16, 22, 38, 225];
    top_panel.children.push(UiNode::label(
        "score_label",
        "SCORE: 0",
        UiAnchor::TopLeft,
        [8.0, 6.0],
    ));
    top_panel.children.push(UiNode::progress_bar(
        "hp_bar",
        UiAnchor::TopLeft,
        [8.0, 34.0],
        [164.0, 16.0],
        1.0,
        [68, 232, 128, 255],
    ));
    hud.root.children.push(top_panel);
    let mut btn = UiNode::button(
        "boost_btn",
        "SPAWN COIN",
        UiAnchor::BottomRight,
        [-14.0, -14.0],
        [136.0, 32.0],
    );
    btn.on_click_event = Some("ui.spawn_coin".into());
    hud.root.children.push(btn);
    let mut tag = UiNode::world_anchor("hero_tag", Some(hero_id.0), [0.0, 1.15, 0.0], [88.0, 22.0]);
    tag.text = "HERO".into();
    hud.root.children.push(tag);
    world.spawn_blueprint(
        EntityBlueprint {
            name: "MainHud".into(),
            ..Default::default()
        }
        .with_comp("ui_canvas", &hud),
    );

    SceneDoc::from_world(&world).save_ron(&project_dir.join("scenes/main.ron"))?;

    Ok(serde_json::json!({
        "project": name,
        "dir": project_dir.display().to_string(),
        "template": format!("{template:?}"),
        "manifest": project_dir.join(PROJECT_MANIFEST_FILENAME).display().to_string(),
        "startup_scene": "res://scenes/main.ron",
        "type_stubs": ".splax/types/splax.d.luau",
    }))
}

/// `splax doctor [--project <dir>]` — project health, scene, script syntax & asset ref validator.
#[allow(dead_code)]
pub fn run_doctor(project_dir_opt: Option<&Path>) -> Result<serde_json::Value, String> {
    run_doctor_with_opts(project_dir_opt, false)
}

/// `splax doctor [--strict] [--project <dir>]` — validates manifest, scenes, prefabs, scripts, and Splat-First contracts.
pub fn run_doctor_with_opts(
    project_dir_opt: Option<&Path>,
    strict: bool,
) -> Result<serde_json::Value, String> {
    engine_scene::plugins::ensure_builtin_components_registered();
    let ctx = ProjectContext::discover(project_dir_opt)?;
    let mut issues: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    // 1. Check startup scene loads cleanly
    let startup_ok = if ctx.manifest.startup_scene.trim().is_empty() {
        warnings.push("manifest.startup_scene is empty".into());
        false
    } else if !ctx.vfs.exists_res(&ctx.manifest.startup_scene) {
        issues.push(format!(
            "Startup scene '{}' not found in project VFS",
            ctx.manifest.startup_scene
        ));
        false
    } else {
        match SceneDoc::load_from_vfs(ctx.vfs.as_ref(), &ctx.manifest.startup_scene) {
            Ok(_) => true,
            Err(e) => {
                issues.push(format!(
                    "Startup scene '{}' failed to parse: {e}",
                    ctx.manifest.startup_scene
                ));
                false
            }
        }
    };

    // 2. Check all Luau scripts under `scripts/` syntax-check cleanly
    let scripts_root = ctx
        .vfs
        .project_root()
        .map(|r| r.join(&ctx.manifest.paths.scripts))
        .unwrap_or_else(|| PathBuf::from(&ctx.manifest.paths.scripts));
    let rt = LuauRuntime::new(&scripts_root)?;
    let mut scripts_checked = 0usize;
    let script_files = ctx.vfs.list_res_dir(&ctx.manifest.paths.scripts);
    for rel in &script_files {
        if rel.ends_with(".luau") || rel.ends_with(".lua") {
            scripts_checked += 1;
            match ctx.vfs.read_res_string(rel) {
                Ok(src) => {
                    if let Err(e) = rt.check_syntax(&src, rel) {
                        issues.push(format!("Luau syntax error in '{rel}': {e}"));
                    }
                }
                Err(e) => issues.push(format!("Cannot read script '{rel}': {e}")),
            }
        }
    }

    // 3. Check Autoload singletons exist
    for al in &ctx.manifest.scripts.autoloads {
        let p1 = format!("{}/{al}.luau", ctx.manifest.paths.scripts.trim_matches('/'));
        let p2 = format!("{}/{al}/init.luau", ctx.manifest.paths.scripts.trim_matches('/'));
        if !ctx.vfs.exists_res(&p1) && !ctx.vfs.exists_res(&p2) {
            issues.push(format!("Configured autoload '{al}' not found at '{p1}'"));
        }
    }

    // 4. Check Luau type stubs presence
    if let Some(root) = ctx.vfs.project_root() {
        if !root.join(".splax/types/splax.d.luau").is_file() {
            warnings.push(
                "Missing .splax/types/splax.d.luau (run `splax script types` to generate)"
                    .into(),
            );
        }
    }

    // Validate project shaders (`shaders/**/*.rgraph.ron` and `shaders/**/*.wgsl`) for WebGPU Core compliance
    let mut shaders_checked = 0usize;
    let mut rgraphs_checked = 0usize;
    if let Some(root) = ctx.vfs.project_root() {
        let shaders_dir = root.join("shaders");
        if shaders_dir.is_dir() {
            let mut stack = vec![shaders_dir];
            while let Some(dir) = stack.pop() {
                let Ok(entries) = std::fs::read_dir(&dir) else {
                    continue;
                };
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        stack.push(p);
                        continue;
                    }
                    let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if name.ends_with(".wgsl") {
                        shaders_checked += 1;
                        match std::fs::read_to_string(&p) {
                            Ok(src) => {
                                if let Err(e) =
                                    engine_render::custom_graph::validate_custom_wgsl(&src)
                                {
                                    issues.push(format!("Shader '{}': {e}", p.display()));
                                }
                            }
                            Err(e) => {
                                issues.push(format!("Failed to read shader '{}': {e}", p.display()));
                            }
                        }
                    } else if name.ends_with(".rgraph.ron") {
                        rgraphs_checked += 1;
                        match std::fs::read_to_string(&p) {
                            Ok(src) => {
                                match ron::from_str::<
                                    engine_core::render_ext::CustomRenderGraphSpec,
                                >(&src)
                                .map_err(|e| {
                                    engine_core::render_ext::explain_custom_render_graph_ron_error(
                                        &src, e,
                                    )
                                }) {
                                    Ok(spec) => {
                                        match spec.validate_splat_first_contract() {
                                            Ok(contract_warnings) => {
                                                for cw in contract_warnings {
                                                    if strict {
                                                        issues.push(format!(
                                                            "RenderGraph '{}' [strict]: {cw}",
                                                            p.display()
                                                        ));
                                                    } else {
                                                        warnings.push(format!(
                                                            "RenderGraph '{}': {cw}",
                                                            p.display()
                                                        ));
                                                    }
                                                }
                                            }
                                            Err(e) => {
                                                issues.push(format!(
                                                    "RenderGraph '{}': {e}",
                                                    p.display()
                                                ));
                                            }
                                        }
                                        for pass in &spec.passes {
                                            if let Some(ref inline) = pass.inline_wgsl {
                                                shaders_checked += 1;
                                                if let Err(e) =
                                                    engine_render::custom_graph::validate_custom_wgsl(inline)
                                                {
                                                    issues.push(format!(
                                                        "RenderGraph '{}' pass '{}': {e}",
                                                        p.display(),
                                                        pass.id
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        issues.push(format!(
                                            "RenderGraph '{}': {e}",
                                            p.display()
                                        ));
                                    }
                                }
                            }
                            Err(e) => {
                                issues.push(format!(
                                    "Failed to read RenderGraph '{}': {e}",
                                    p.display()
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Inspect scenes for Splat-First health (prefab_ref URIs, 0-geometry custom passes, >500 unbaked SDFs)
    let mut scenes_checked = 0usize;
    let mut seen_scene_uris: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    for rel in ctx.vfs.list_res_dir(&ctx.manifest.paths.scenes) {
        if rel.ends_with(".ron") {
            seen_scene_uris.insert(rel.trim_start_matches("res://").to_string());
        }
    }
    let startup_trimmed = ctx.manifest.startup_scene.trim().trim_start_matches("res://");
    if !startup_trimmed.is_empty() && ctx.vfs.exists_res(startup_trimmed) {
        seen_scene_uris.insert(startup_trimmed.to_string());
    }
    for scene_uri in seen_scene_uris {
        scenes_checked += 1;
        match SceneDoc::load_from_vfs(ctx.vfs.as_ref(), &scene_uri) {
            Ok(doc) => {
                let mut geom_count = 0usize;
                let mut unbaked_sdf_count = 0usize;
                let mut has_custom_pass = false;
                for bp in &doc.entities {
                    if bp.has_comp("custom_render_pass") {
                        has_custom_pass = true;
                    }
                    if bp.has_comp("procedural_sdf") && !bp.has_comp("splat_asset_ref") {
                        unbaked_sdf_count += 1;
                    }
                    if bp.has_comp("procedural_sdf")
                        || bp.has_comp("splat_asset")
                        || bp.has_comp("splat_asset_ref")
                        || bp.has_comp("dynamic_splat")
                        || bp.has_comp("textured_surface")
                        || bp.has_comp("csg_group")
                        || bp.has_comp("prefab_ref")
                    {
                        geom_count += 1;
                    }
                    if let Some(prefab_ref) =
                        bp.get_comp::<engine_ecs::components::PrefabRefComp>("prefab_ref")
                    {
                        let uri = prefab_ref.source_uri.trim();
                        if uri.is_empty() {
                            issues.push(format!(
                                "Scene '{}' entity '{}' has empty PrefabRefComp source_uri",
                                scene_uri, bp.name
                            ));
                        } else if !ctx.vfs.exists_res(uri) {
                            issues.push(format!(
                                "Scene '{}' entity '{}' references missing prefab '{}'",
                                scene_uri, bp.name, uri
                            ));
                        }
                    }
                }
                if has_custom_pass && geom_count == 0 {
                    let msg = format!(
                        "Scene '{scene_uri}' attaches a Custom RenderGraph with 0 3DGS/surface geometry entities (post-only / shader-bypass anti-pattern)"
                    );
                    if strict {
                        issues.push(msg);
                    } else {
                        warnings.push(msg);
                    }
                }
                if unbaked_sdf_count > 500 {
                    let msg = format!(
                        "Scene '{scene_uri}' contains {unbaked_sdf_count} (>500) unbaked ProceduralSdfComp entities; run `splax scene bake-splats` to bake into persistent splat assets"
                    );
                    if strict {
                        issues.push(msg);
                    } else {
                        warnings.push(msg);
                    }
                }
            }
            Err(e) => {
                issues.push(format!("Scene '{scene_uri}' failed to parse: {e}"));
            }
        }
    }

    Ok(serde_json::json!({
        "healthy": issues.is_empty(),
        "strict": strict,
        "project_name": ctx.manifest.name,
        "engine_version": ctx.manifest.engine_version,
        "startup_scene": ctx.manifest.startup_scene,
        "startup_scene_ok": startup_ok,
        "scenes_checked": scenes_checked,
        "scripts_checked": scripts_checked,
        "shaders_checked": shaders_checked,
        "rgraphs_checked": rgraphs_checked,
        "autoloads": ctx.manifest.scripts.autoloads,
        "issues": issues,
        "warnings": warnings,
    }))
}

/// `splax pack [--project <dir>] --out <dist_dir_or_pak>`
pub fn run_pack(project_dir_opt: Option<&Path>, out: &Path) -> Result<serde_json::Value, String> {
    let ctx = ProjectContext::discover(project_dir_opt)?;
    let root = ctx
        .vfs
        .project_root()
        .ok_or_else(|| "Cannot pack from an already-packed .splaxpak archive".to_string())?;

    let is_pak_file = out
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("splaxpak"))
        .unwrap_or(false);
    let pak_path = if is_pak_file {
        out.to_path_buf()
    } else {
        std::fs::create_dir_all(out)
            .map_err(|e| format!("Failed to create dist dir '{}': {e}", out.display()))?;
        out.join("game.splaxpak")
    };

    let report = pack_directory_to_splaxpak(root, &pak_path)?;

    // If packing into a dist directory and a sibling `splax-player` binary exists, copy it alongside `game.splaxpak`!
    let mut copied_player: Option<String> = None;
    if !is_pak_file {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(bin_dir) = exe.parent() {
                let player_name = if cfg!(windows) {
                    "splax-player.exe"
                } else {
                    "splax-player"
                };
                let src_player = bin_dir.join(player_name);
                if src_player.is_file() {
                    let dst_player = out.join(player_name);
                    if std::fs::copy(&src_player, &dst_player).is_ok() {
                        copied_player = Some(dst_player.display().to_string());
                    }
                }
            }
        }
    }

    Ok(serde_json::json!({
        "project": ctx.manifest.name,
        "pak_path": report.out_path,
        "file_count": report.file_count,
        "raw_bytes": report.raw_bytes,
        "packed_bytes": report.packed_bytes,
        "bundled_player": copied_player,
    }))
}

/// Locate a sibling SplaX binary (`splax-player` or `splax-studio`) next to `splax`.
fn find_sibling_binary(base_name: &str) -> Result<PathBuf, String> {
    let fname = if cfg!(windows) {
        format!("{base_name}.exe")
    } else {
        base_name.to_string()
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let cand = dir.join(&fname);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    Err(format!(
        "Could not locate sibling binary '{fname}' next to `splax` (build with `cargo build -p {base_name}`)"
    ))
}

/// `splax run [--project <dir>] [--pak <file>] [--scene <uri>] [--dev-ipc]`
pub fn run_launch_player(
    project: Option<&Path>,
    pak: Option<&Path>,
    scene: Option<&str>,
    dev_ipc: bool,
) -> Result<serde_json::Value, String> {
    let bin = find_sibling_binary("splax-player")?;
    let mut cmd = std::process::Command::new(&bin);
    if let Some(p) = pak {
        cmd.arg("--pak").arg(p);
    } else if let Some(p) = project {
        cmd.arg("--project").arg(p);
    }
    if let Some(sc) = scene {
        cmd.arg("--scene").arg(sc);
    }
    if dev_ipc {
        cmd.arg("--dev-ipc");
    }
    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to launch {}: {e}", bin.display()))?;
    Ok(serde_json::json!({
        "launched": bin.display().to_string(),
        "pid": child.id(),
    }))
}

/// `splax studio [--project <dir>] [--scene <uri>]`
pub fn run_launch_studio(
    project: Option<&Path>,
    scene: Option<&str>,
) -> Result<serde_json::Value, String> {
    let bin = find_sibling_binary("splax-studio")?;
    let mut cmd = std::process::Command::new(&bin);
    if let Some(p) = project {
        cmd.arg("--project").arg(p);
    }
    if let Some(sc) = scene {
        cmd.arg(sc);
    }
    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to launch {}: {e}", bin.display()))?;
    Ok(serde_json::json!({
        "launched": bin.display().to_string(),
        "pid": child.id(),
    }))
}
