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

/// CPU-only production architecture & SDK integrity gate:
/// 1. Enforces all 6 Cargo workspace dependency red lines (engine vs script decoupling, L1 headless purity,
///    `engine-ecs` Fan-Out = 1, optional `engine-script` in `engine-runtime`, and clean Player crates).
/// 2. Verifies `scripts/types/splax.d.luau` stays byte-synchronized with `engine_script::generate_luau_type_stubs()`.
#[test]
fn workspace_engine_script_boundary_and_stub_sync_gate() {
    let root = repo_root_dir();

    fn deps_section(cargo_toml: &str) -> String {
        let mut out = String::new();
        let mut in_deps = false;
        for line in cargo_toml.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('[') {
                in_deps = trimmed == "[dependencies]"
                    || (trimmed.starts_with("[target.") && trimmed.ends_with(".dependencies]"));
                continue;
            }
            if in_deps && !trimmed.starts_with('#') {
                out.push_str(trimmed);
                out.push('\n');
            }
        }
        out
    }

    // 1. All lower engine crates MUST NOT depend on `engine-script` or `mlua`
    let lower_engine_crates = [
        "engine-core",
        "engine-render-config",
        "engine-curve",
        "engine-contact",
        "engine-vfx",
        "engine-cinematics",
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
        "engine-ecs",
        "engine-scene",
        "engine-samples",
        "engine-assets",
        "engine-command",
        "engine-gpu",
        "engine-physics-mpm",
        "engine-render",
    ];
    for name in lower_engine_crates {
        let toml = std::fs::read_to_string(root.join("crates").join(name).join("Cargo.toml"))
            .unwrap_or_else(|e| panic!("missing Cargo.toml for {name}: {e}"));
        let deps = deps_section(&toml);
        for forbidden in ["engine-script", "mlua"] {
            assert!(
                !deps.contains(forbidden),
                "Architecture red line violated: crate '{name}' must not depend on '{forbidden}'"
            );
        }
    }

    // 2. `engine-ecs` Fan-Out = 1 (ONLY `engine-core` among workspace engine-* crates)
    let ecs_deps = deps_section(
        &std::fs::read_to_string(root.join("crates/engine-ecs/Cargo.toml")).unwrap(),
    );
    let ecs_engine_deps: Vec<&str> = ecs_deps
        .lines()
        .filter_map(|l| l.split(['=', '.']).next().map(str::trim))
        .filter(|k| k.starts_with("engine-"))
        .collect();
    assert_eq!(
        ecs_engine_deps,
        vec!["engine-core"],
        "engine-ecs must stay L1 (Fan-Out = 1: only engine-core)"
    );

    // 3. 6 L1 headless crates MUST NOT depend on wgpu/egui/mlua/engine-ecs/ureq
    for name in [
        "engine-curve",
        "engine-contact",
        "engine-vfx",
        "engine-cinematics",
        "engine-debug",
        "engine-input",
    ] {
        let deps = deps_section(
            &std::fs::read_to_string(root.join("crates").join(name).join("Cargo.toml")).unwrap(),
        );
        for forbidden in ["wgpu", "egui", "mlua", "engine-ecs", "ureq"] {
            assert!(
                !deps.contains(forbidden),
                "L1 headless red line violated: '{name}' must not depend on '{forbidden}'"
            );
        }
    }

    // 4. `engine-script` MUST NOT pull rendering, runtime, editor, or sample crates
    let script_deps = deps_section(
        &std::fs::read_to_string(root.join("crates/engine-script/Cargo.toml")).unwrap(),
    );
    for forbidden in [
        "wgpu",
        "egui",
        "engine-gpu",
        "engine-render",
        "engine-runtime",
        "engine-editor",
        "engine-samples",
    ] {
        assert!(
            !script_deps.contains(forbidden),
            "Script layer red line violated: engine-script must not depend on '{forbidden}'"
        );
    }

    // 5. `engine-runtime` MUST keep `engine-script` strictly optional (`2B` decoupling invariant)
    let rt_toml =
        std::fs::read_to_string(root.join("crates/engine-runtime/Cargo.toml")).unwrap();
    let rt_deps = deps_section(&rt_toml);
    let script_line = rt_deps
        .lines()
        .find(|l| l.starts_with("engine-script"))
        .expect("engine-runtime must declare optional engine-script dependency");
    assert!(
        script_line.contains("optional = true"),
        "engine-runtime must keep engine-script optional = true for script-free builds: {script_line}"
    );

    // 6. All 3 distribution Players MUST stay 0 egui/engine-editor/engine-samples/ureq
    for player in ["player", "player-web", "player-mobile"] {
        let deps = deps_section(
            &std::fs::read_to_string(root.join("apps").join(player).join("Cargo.toml")).unwrap(),
        );
        for forbidden in ["egui", "engine-editor", "engine-samples", "ureq"] {
            assert!(
                !deps.contains(forbidden),
                "Player red line violated: apps/{player} must not depend on '{forbidden}'"
            );
        }
    }

    // 7. Checked-in `scripts/types/splax.d.luau` MUST stay synchronized with `generate_luau_type_stubs()`
    let checked_in = std::fs::read_to_string(root.join("scripts/types/splax.d.luau"))
        .expect("scripts/types/splax.d.luau must exist")
        .replace("\r\n", "\n");
    let generated = engine_script::generate_luau_type_stubs().replace("\r\n", "\n");
    assert_eq!(
        checked_in.trim_end(),
        generated.trim_end(),
        "scripts/types/splax.d.luau drifted from engine_script::generate_luau_type_stubs() — re-run `splax script types`"
    );
}
