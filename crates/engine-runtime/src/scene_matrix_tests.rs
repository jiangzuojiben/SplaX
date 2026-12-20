use crate::host::{EngineHost, EngineMode};
use engine_command::command::{CommandSource, EngineCommand, SimControl};
use engine_gpu::context::GpuContext;
use engine_scene::scene_doc::SceneDoc;
use std::path::PathBuf;

fn repo_root_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn repo_scenes_dir() -> PathBuf {
    repo_root_dir().join("scenes")
}

/// CPU-only documentation regression gate:
/// Ensures every test scene in `scenes/` has a corresponding non-empty Markdown guide
/// under `Contents/scenes/<stem>.md`, is indexed in `Contents/README.md`, and the
/// decoupled Luau sync script `scripts/editor/scene_doc_sync.luau` exists and loads cleanly.
#[test]
fn all_scenes_have_matching_contents_docs() {
    let root = repo_root_dir();
    let scenes_dir = root.join("scenes");
    let contents_readme = root.join("Contents").join("README.md");
    let contents_scenes_dir = root.join("Contents").join("scenes");

    let readme_text = std::fs::read_to_string(&contents_readme).unwrap_or_else(|e| {
        panic!(
            "missing or unreadable index {}: {e}",
            contents_readme.display()
        )
    });
    assert!(
        readme_text.trim_start().starts_with("# "),
        "Contents/README.md must begin with a Markdown heading"
    );

    let mut scene_files: Vec<PathBuf> = std::fs::read_dir(&scenes_dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", scenes_dir.display()))
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("ron") | Some("json")
            )
        })
        .collect();
    scene_files.sort();
    assert!(
        scene_files.len() >= 23,
        "expected >= 23 scene files, found {}",
        scene_files.len()
    );

    for scene_path in &scene_files {
        let stem = scene_path
            .file_stem()
            .and_then(|s| s.to_str())
            .expect("scene file must have valid UTF-8 stem");
        let doc_path = contents_scenes_dir.join(format!("{stem}.md"));
        let doc_text = std::fs::read_to_string(&doc_path).unwrap_or_else(|e| {
            panic!(
                "scene '{}' is missing matching doc '{}': {e}",
                scene_path.display(),
                doc_path.display()
            )
        });
        assert!(
            doc_text.trim_start().starts_with("# "),
            "doc '{}' must begin with a Markdown H1 heading",
            doc_path.display()
        );
        assert!(
            doc_text.len() >= 200,
            "doc '{}' looks unexpectedly short ({} bytes)",
            doc_path.display(),
            doc_text.len()
        );
        let expected_index_ref = format!("Contents/scenes/{stem}.md");
        assert!(
            readme_text.contains(&expected_index_ref),
            "Contents/README.md must index '{expected_index_ref}'"
        );
    }

    // Verify decoupled Luau editor hook script exists and loads cleanly against repo VFS
    let sync_script = root
        .join("scripts")
        .join("editor")
        .join("scene_doc_sync.luau");
    assert!(
        sync_script.is_file(),
        "missing editor script {}",
        sync_script.display()
    );
    let vfs = engine_vfs::DirVfs::new(root.clone(), root.join(".splax_test_user"));
    let mut editor_scripts = engine_script::EditorScriptHost::new();
    editor_scripts.reload(&vfs);
    assert!(
        editor_scripts
            .loaded_modules()
            .iter()
            .any(|m| m.ends_with("scene_doc_sync.luau")),
        "EditorScriptHost failed to load scripts/editor/scene_doc_sync.luau; loaded={:?}",
        editor_scripts.loaded_modules()
    );
}

/// CPU-only invariant test: every built-in preset in `engine_samples::BUILTIN_PRESETS`
/// constructs cleanly and roundtrips losslessly through `SceneDoc` RON.
#[test]
fn all_builtin_presets_load_and_ron_roundtrip() {
    engine_scene::plugins::ensure_builtin_components_registered();
    assert!(
        engine_samples::BUILTIN_PRESETS.len() >= 20,
        "expected >= 20 registered presets, got {}",
        engine_samples::BUILTIN_PRESETS.len()
    );

    for &preset_name in engine_samples::BUILTIN_PRESETS {
        let world = engine_samples::builtin_world_by_name(preset_name)
            .unwrap_or_else(|| panic!("BUILTIN_PRESETS entry '{preset_name}' failed to load"));
        let count = world.entity_count();
        assert!(
            count > 0,
            "preset '{preset_name}' produced an empty GameWorld"
        );

        let doc = SceneDoc::from_world(&world);
        let ron_str = ron::ser::to_string_pretty(&doc, ron::ser::PrettyConfig::default())
            .unwrap_or_else(|e| panic!("preset '{preset_name}' failed to serialize RON: {e}"));
        let decoded = SceneDoc::load_from_str(&ron_str, "ron", preset_name)
            .unwrap_or_else(|e| panic!("preset '{preset_name}' failed to deserialize RON: {e}"));
        let restored = decoded.to_world();
        assert_eq!(
            restored.entity_count(),
            count,
            "preset '{preset_name}' RON roundtrip entity count mismatch"
        );
    }
}

/// Global Scene Matrix Regression Gate:
/// Discovers every `.ron` and `.json` file under `scenes/` and validates:
/// 1. `SceneDoc::load_from_path` + RON roundtrip entity count parity
/// 2. `EngineHost` headless load + GPU splat/instance assembly (zero panics)
/// 3. Play mode transition + 10 deterministic simulation frames (`dt = 1/60`)
/// 4. Headless GPU `render_frame_to_rgba8` valid dimensions & non-black pixels
/// 5. `stop_play()` rollback restoring `EngineMode::Edit` and exact entity count
#[test]
fn all_scenes_deserialize_roundtrip_step_render_and_rollback() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let scenes_dir = repo_scenes_dir();
    let mut scene_files: Vec<PathBuf> = std::fs::read_dir(&scenes_dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", scenes_dir.display()))
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .filter(|p| {
            matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("ron") | Some("json")
            )
        })
        .collect();
    scene_files.sort();

    assert!(
        scene_files.len() >= 22,
        "expected >= 22 scene files in {}, found {}: {:?}",
        scenes_dir.display(),
        scene_files.len(),
        scene_files
            .iter()
            .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .collect::<Vec<_>>()
    );

    for scene_path in &scene_files {
        let label = scene_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();

        // 1. SceneDoc load & RON roundtrip
        let doc = SceneDoc::load_from_path(scene_path)
            .unwrap_or_else(|e| panic!("[{label}] SceneDoc::load_from_path failed: {e}"));
        let original_world = doc.to_world();
        let original_count = original_world.entity_count();
        assert!(original_count > 0, "[{label}] loaded zero entities");

        let roundtrip_ron = ron::ser::to_string_pretty(
            &SceneDoc::from_world(&original_world),
            ron::ser::PrettyConfig::default(),
        )
        .unwrap_or_else(|e| panic!("[{label}] to_string_pretty failed: {e}"));
        let roundtrip_world = SceneDoc::load_from_str(&roundtrip_ron, "ron", &label)
            .unwrap_or_else(|e| panic!("[{label}] RON roundtrip decode failed: {e}"))
            .to_world();
        assert_eq!(
            roundtrip_world.entity_count(),
            original_count,
            "[{label}] RON roundtrip changed entity count"
        );

        // 2. EngineHost load + GPU assembly
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            256,
            160,
            Some(scene_path),
        );
        host.install_test_samples();
        let edit_count = host.state.world.entity_count();
        assert!(
            edit_count > 0,
            "[{label}] EngineHost loaded 0 entities from scene"
        );

        // 3. Enter Play & step 10 deterministic frames
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::SetSimControl {
                control: SimControl::Play,
            },
            None,
        )
        .unwrap_or_else(|e| panic!("[{label}] enter Play failed: {e}"));
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert!(
            matches!(host.mode, EngineMode::Play { .. }),
            "[{label}] host failed to enter Play mode: {:?}",
            host.mode
        );

        for _ in 0..10 {
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Cli,
                EngineCommand::StepSim {
                    frames: 1,
                    dt: Some(1.0 / 60.0),
                },
                None,
            )
            .unwrap_or_else(|e| panic!("[{label}] StepSim failed: {e}"));
            host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        }

        // 4. Headless GPU render sanity check
        let eff_cam = host.effective_camera();
        let eff_settings = host.effective_render_settings();
        host.sync_scene_lighting(&eff_settings);
        let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &host.pool,
            &host.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            10.0 / 60.0,
            1,
        );
        assert!(
            w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize,
            "[{label}] invalid rendered RGBA buffer size: {}x{} ({} bytes)",
            w,
            h,
            rgba.len()
        );
        let non_black = rgba
            .chunks_exact(4)
            .filter(|px| px[0] > 8 || px[1] > 8 || px[2] > 8)
            .count();
        assert!(
            non_black > 0,
            "[{label}] rendered frame is completely black ({w}x{h})"
        );

        // 5. Stop rollback check
        host.stop_play();
        host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
        assert_eq!(
            host.mode,
            EngineMode::Edit,
            "[{label}] stop_play did not restore Edit mode"
        );
        assert_eq!(
            host.state.world.entity_count(),
            edit_count,
            "[{label}] stop_play did not restore Edit entity count"
        );
    }
}

/// CPU-only production architecture & SDK integrity gate (full 41-member transitive graph):
/// 1. Parses `cargo metadata --locked --format-version 1 --offline` and verifies 100% bi-directional
///    layer classification of EVERY workspace member (zero unclassified crates!).
/// 2. Runs isolated per-package `cargo tree --locked --offline -p <pkg> --target all -e normal,build`
///    closures across ALL 41 distinct workspace roots + all 4 release target triples for the 3 shipping
///    Players (avoiding workspace feature-unification and host-target blind spots) to enforce all
///    L0/L0.5/L1/L2/L2.5/L3/L4 transitive dependency contracts (including an explicit workspace
///    allowlist for L2.5 `engine-script`, `engine-runtime --no-default-features`, `engine-ecs` Fan-Out = 1,
///    6 zero-ECS crates, `splax-harness`, `splax`, `xtask`, and all 3 shipping Players).
/// 3. Verifies `scripts/types/splax.d.luau` stays byte-synchronized with `engine_script::generate_luau_type_stubs()`.
/// 4. Requires `templates/web_shell/luau_bridge.js` to pass Node ES module `--check` (no silent skip).
#[test]
fn workspace_engine_script_boundary_and_stub_sync_gate() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::process::{Command, Stdio};

    let root = repo_root_dir();

    // 1. Enumerate EVERY workspace member via `cargo metadata` (bi-directional coverage check)
    let meta_out = Command::new("cargo")
        .args(["metadata", "--locked", "--format-version", "1", "--offline"])
        .current_dir(&root)
        .output()
        .expect("cargo metadata must succeed");
    assert!(
        meta_out.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&meta_out.stderr)
    );
    let meta: serde_json::Value =
        serde_json::from_slice(&meta_out.stdout).expect("parse cargo metadata JSON");

    let mut pkg_id_to_name: BTreeMap<String, String> = BTreeMap::new();
    for pkg in meta["packages"].as_array().expect("packages array") {
        let id = pkg["id"].as_str().unwrap().to_string();
        let name = pkg["name"].as_str().unwrap().to_string();
        pkg_id_to_name.insert(id, name);
    }

    let workspace_members: BTreeSet<String> = meta["workspace_members"]
        .as_array()
        .expect("workspace_members array")
        .iter()
        .map(|v| {
            let id = v.as_str().unwrap();
            pkg_id_to_name
                .get(id)
                .cloned()
                .unwrap_or_else(|| panic!("unknown workspace member id {id}"))
        })
        .collect();

    let l0_crates = ["engine-core", "engine-render-config"];
    let l1_zero_ecs = [
        "engine-curve",
        "engine-contact",
        "engine-vfx",
        "engine-cinematics",
        "engine-debug",
        "engine-input",
    ];
    let l1_crates = [
        "engine-ecs",
        "engine-vfs",
        "engine-splat",
        "engine-volume",
        "engine-wind",
        "engine-terrain",
        "engine-water",
        "engine-pcg",
        "engine-chemistry",
        "engine-anim",
        "engine-gas",
        "engine-destruct",
        "engine-gameplay",
        "engine-audio",
        "engine-ui",
        "engine-input",
        "engine-debug",
        "engine-curve",
        "engine-contact",
        "engine-vfx",
        "engine-cinematics",
    ];
    let l2_crates = [
        "engine-scene",
        "engine-pipeline",
        "engine-assets",
        "engine-command",
        "engine-samples",
        "engine-gpu",
        "engine-physics-mpm",
        "engine-render",
    ];
    let l2_5_crates = ["engine-script"];
    let l3_crates = ["engine-runtime"];
    let l4_players = ["splax-player", "splax-player-web", "splax-player-mobile"];
    let l4_other = ["engine-editor", "splax-studio", "splax-harness", "splax", "xtask"];

    let mut classified: BTreeSet<String> = BTreeSet::new();
    for group in [
        &l0_crates[..],
        &l1_crates[..],
        &l2_crates[..],
        &l2_5_crates[..],
        &l3_crates[..],
        &l4_players[..],
        &l4_other[..],
    ] {
        for &name in group {
            assert!(
                classified.insert(name.to_string()),
                "Duplicate crate classification in architectural gate: '{name}'"
            );
        }
    }
    let unclassified: Vec<_> = workspace_members.difference(&classified).cloned().collect();
    let stale_classified: Vec<_> = classified.difference(&workspace_members).cloned().collect();
    assert!(
        unclassified.is_empty() && stale_classified.is_empty(),
        "Workspace member coverage mismatch! Unclassified: {unclassified:?}, Stale: {stale_classified:?}"
    );
    assert_eq!(
        classified.len(),
        workspace_members.len(),
        "Classified crate count must equal exact workspace member count"
    );

    let mut checked_roots: BTreeSet<String> = BTreeSet::new();

    // Helper: compute isolated transitive normal+build dependency package names (excluding root itself)
    // via `cargo tree --locked --offline -p <pkg> -e normal,build --prefix none`.
    let mut transitive_deps = |pkg: &str, target: &str, extra_args: &[&str]| -> BTreeSet<String> {
        let mut cmd = Command::new("cargo");
        cmd.args([
            "tree",
            "--locked",
            "--offline",
            "-p",
            pkg,
            "--target",
            target,
            "-e",
            "normal,build",
            "--prefix",
            "none",
        ]);
        cmd.args(extra_args);
        let out = cmd
            .current_dir(&root)
            .output()
            .unwrap_or_else(|e| panic!("cargo tree failed for {pkg}: {e}"));
        assert!(
            out.status.success(),
            "cargo tree -p {pkg} --target {target} {extra_args:?} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        checked_roots.insert(pkg.to_string());
        let stdout = String::from_utf8_lossy(&out.stdout);
        let mut names = BTreeSet::new();
        for (idx, line) in stdout.lines().enumerate() {
            if idx == 0 {
                continue; // skip root line itself
            }
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('[') {
                continue;
            }
            if let Some(crate_name) = trimmed.split_whitespace().next() {
                if crate_name != pkg {
                    names.insert(crate_name.to_string());
                }
            }
        }
        names
    };

    let assert_none_present = |pkg: &str, deps: &BTreeSet<String>, forbidden: &[&str], label: &str| {
        for &f in forbidden {
            assert!(
                !deps.contains(f),
                "{label} red line violated: '{pkg}' transitively depends on forbidden crate '{f}'"
            );
        }
    };

    // 2. L0 & L0.5: strictly 0 wgpu, egui, mlua, ureq, serde_json, ron, schemars in default standalone tree
    for &pkg in &l0_crates {
        let deps = transitive_deps(pkg, "all", &[]);
        assert_none_present(
            pkg,
            &deps,
            &["wgpu", "egui", "mlua", "ureq", "serde_json", "ron", "schemars"],
            "L0/L0.5",
        );
    }

    // 3. All 21 L1 crates: strictly 0 wgpu, egui, mlua, engine-script, ureq, engine-render-config
    for &pkg in &l1_crates {
        let deps = transitive_deps(pkg, "all", &[]);
        assert_none_present(
            pkg,
            &deps,
            &[
                "wgpu",
                "egui",
                "mlua",
                "engine-script",
                "ureq",
                "engine-render-config",
            ],
            "L1 headless",
        );
        if l1_zero_ecs.contains(&pkg) {
            assert_none_present(pkg, &deps, &["engine-ecs"], "L1 zero-ECS");
        }
        if pkg == "engine-ecs" {
            // `engine-ecs` Fan-Out = 1 (ONLY `engine-core` among workspace engine-* crates)
            let ecs_engine_deps: Vec<String> = deps
                .iter()
                .filter(|n| n.starts_with("engine-"))
                .cloned()
                .collect();
            assert_eq!(
                ecs_engine_deps,
                vec!["engine-core".to_string()],
                "engine-ecs must stay L1 (Fan-Out = 1: only engine-core)"
            );
        }
    }

    // 4. All 8 L2 crates (including `engine-pipeline`!): strictly 0 engine-script, mlua, egui
    for &pkg in &l2_crates {
        let deps = transitive_deps(pkg, "all", &[]);
        assert_none_present(pkg, &deps, &["engine-script", "mlua", "egui"], "L2");
    }

    // 5. L2.5 `engine-script`: strict third-party forbidden list + explicit workspace allowlist (L0 `engine-core` + L1 ONLY!)
    //    Any new L0.5 (`engine-render-config`), L2 (`engine-pipeline`, `engine-assets`, `engine-command`, etc.),
    //    L3, or L4 workspace dependency is automatically rejected by the allowlist.
    let script_deps = transitive_deps("engine-script", "all", &[]);
    assert_none_present("engine-script", &script_deps, &["wgpu", "egui", "ureq"], "L2.5 script");
    let mut allowed_script_ws: BTreeSet<String> = l1_crates.iter().map(|s| s.to_string()).collect();
    allowed_script_ws.insert("engine-core".to_string());
    let forbidden_script_ws: Vec<String> = script_deps
        .iter()
        .filter(|dep| workspace_members.contains(*dep) && !allowed_script_ws.contains(*dep))
        .cloned()
        .collect();
    assert!(
        forbidden_script_ws.is_empty(),
        "L2.5 engine-script workspace allowlist violated (only L0 engine-core + L1 allowed): {forbidden_script_ws:?}"
    );

    // 6. L3 `engine-runtime`: 0 egui in default; 0 engine-script/mlua/egui under `--no-default-features`
    let rt_default_deps = transitive_deps("engine-runtime", "all", &[]);
    assert_none_present("engine-runtime", &rt_default_deps, &["egui"], "L3 runtime default");
    let rt_noscript_deps = transitive_deps("engine-runtime", "all", &["--no-default-features"]);
    assert_none_present(
        "engine-runtime --no-default-features",
        &rt_noscript_deps,
        &["engine-script", "mlua", "egui"],
        "L3 runtime script-free",
    );

    // 7. L4 shipping Players (`--target all` + explicit 4 distribution target triples) & L4 other crates
    for &player in &l4_players {
        let deps = transitive_deps(player, "all", &[]);
        assert_none_present(
            player,
            &deps,
            &["egui", "engine-editor", "engine-samples", "splax-studio", "ureq"],
            "L4 Player (--target all)",
        );
    }
    let player_release_targets = [
        ("splax-player", "x86_64-pc-windows-msvc"),
        ("splax-player-web", "wasm32-unknown-unknown"),
        ("splax-player-mobile", "aarch64-linux-android"),
        ("splax-player-mobile", "aarch64-apple-ios"),
    ];
    let mut checked_player_targets: BTreeSet<(String, String)> = BTreeSet::new();
    for &(player, target) in &player_release_targets {
        let deps = transitive_deps(player, target, &[]);
        assert_none_present(
            &format!("{player} ({target})"),
            &deps,
            &["egui", "engine-editor", "engine-samples", "splax-studio", "ureq"],
            "L4 Player release target",
        );
        if player == "splax-player-web" {
            assert_none_present(
                &format!("{player} ({target})"),
                &deps,
                &["mlua"],
                "L4 Web Player (no native mlua C FFI on wasm32)",
            );
        }
        checked_player_targets.insert((player.to_string(), target.to_string()));
    }
    assert_eq!(
        checked_player_targets.len(),
        player_release_targets.len(),
        "All 4 Player release targets must be explicitly verified"
    );

    // Remaining L4 workspace roots so 41/41 distinct workspace members are audited!
    let harness_deps = transitive_deps("splax-harness", "all", &[]);
    assert_none_present(
        "splax-harness",
        &harness_deps,
        &["engine-editor", "splax-studio"],
        "L4 Harness",
    );
    let editor_deps = transitive_deps("engine-editor", "all", &[]);
    assert_none_present(
        "engine-editor",
        &editor_deps,
        &["splax-studio", "splax-player", "splax-player-web", "splax-player-mobile"],
        "L4 Editor",
    );
    let studio_deps = transitive_deps("splax-studio", "all", &[]);
    assert_none_present(
        "splax-studio",
        &studio_deps,
        &["splax-player", "splax-player-web", "splax-player-mobile", "splax-harness"],
        "L4 Studio",
    );
    let cli_deps = transitive_deps("splax", "all", &[]);
    assert_none_present(
        "splax",
        &cli_deps,
        &["egui", "engine-editor", "splax-studio"],
        "L4 CLI",
    );
    let xtask_deps = transitive_deps("xtask", "all", &[]);
    assert_none_present(
        "xtask",
        &xtask_deps,
        &["egui", "wgpu", "engine-editor", "splax-studio"],
        "L4 xtask",
    );

    // Explicitly assert 100% of workspace members (41/41) were audited via isolated `cargo tree`!
    assert_eq!(
        checked_roots, workspace_members,
        "Every single workspace member must be verified by cargo tree (checked={}, total={})",
        checked_roots.len(),
        workspace_members.len()
    );

    // 8. Checked-in `scripts/types/splax.d.luau` MUST stay synchronized with `generate_luau_type_stubs()`
    let checked_in = std::fs::read_to_string(root.join("scripts/types/splax.d.luau"))
        .expect("scripts/types/splax.d.luau must exist")
        .replace("\r\n", "\n");
    let generated = engine_script::generate_luau_type_stubs().replace("\r\n", "\n");
    assert_eq!(
        checked_in.trim_end(),
        generated.trim_end(),
        "scripts/types/splax.d.luau drifted from engine_script::generate_luau_type_stubs() — re-run `splax script types`"
    );

    // 9. Web shell ES module syntax gate (`templates/web_shell/luau_bridge.js`, prevents B01 regressions).
    //    Mandatory: fail explicitly if `node` is unavailable or reports a parse error.
    let bridge_js = std::fs::read(root.join("templates/web_shell/luau_bridge.js"))
        .expect("templates/web_shell/luau_bridge.js must exist");
    let mut child = Command::new("node")
        .args(["--input-type=module", "--check"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("node must be installed on PATH to validate templates/web_shell/luau_bridge.js");
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write;
        stdin
            .write_all(&bridge_js)
            .expect("write luau_bridge.js to node --check stdin");
    }
    let res = child.wait_with_output().expect("wait for node --check");
    assert!(
        res.status.success(),
        "templates/web_shell/luau_bridge.js failed ES module syntax check:\n{}",
        String::from_utf8_lossy(&res.stderr)
    );
}
