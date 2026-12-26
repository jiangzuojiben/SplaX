//! Multi-platform game packaging (`splax build`), Export Templates management (`splax templates`),
//! and built-in WebGPU local preview HTTP server (`splax serve`).

use crate::minitool_audit::audit_and_pack_xhs_minitool;
use crate::pack_graph::{
    AutoBakeReport, PackAnalysisReport, TextureCookReport, analyze_project_pack,
    cook_auto_bake_heavy_sdfs, cook_platform_textures,
};
use crate::spxlite::{bake_project_to_spxlite_with_options, render_spxlite_data_js};
use clap::{Subcommand, ValueEnum};
use engine_core::platform::PlatformKind;
use engine_script::transpile_project_scripts_to_static_js;
use engine_vfs::{
    BilibiliH5Preset, BilibiliMiniGamePreset, CHUNKS_MANIFEST_FILENAME, CanvasMode, ChunkManifest,
    ChunkManifestEntry, ChunkStrategy, DesktopPreset, ENGINE_VERSION_STR, EXPORT_PRESETS_FILENAME,
    ExportPreset, ExportPresetsFile, MobilePreset, PackMode, ProjectContext, ScreenOrientation,
    SplaxPakCookOptions, WebPreset, XhsMiniToolPreset, embed_splaxpak_into_executable,
    pack_directory_with_options, sha256_hex,
};
use flate2::Compression;
use flate2::write::GzEncoder;
use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Copy, Clone, Debug, ValueEnum, PartialEq, Eq)]
pub enum PackModeArg {
    /// Dependency-graph tree-shaking from startup_scene, entry_scenes, autoloads & force_include_globs
    Reachable,
    /// Legacy full-directory pack filtered only by include/exclude globs
    All,
}

impl PackModeArg {
    pub fn to_pack_mode(self) -> PackMode {
        match self {
            Self::Reachable => PackMode::ReachableFromRoots,
            Self::All => PackMode::AllResources,
        }
    }
}

#[derive(Subcommand)]
pub enum PackAction {
    /// Analyze project asset dependency graph, culled files, missing refs, dynamic path risks, and L3 chunks
    Analyze {
        #[arg(long, value_enum, default_value_t = BuildTargetArg::Windows)]
        target: BuildTargetArg,
        #[arg(long, value_enum)]
        pack_mode: Option<PackModeArg>,
        /// Preview L3 per-scene chunk partitioning (`chunks.manifest.json`)
        #[arg(long)]
        chunk_by_scene: bool,
        /// Number of top largest kept files to list
        #[arg(long, default_value_t = 20)]
        top: usize,
        /// Optional JSON output path to save full analysis report
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Clone, Debug, Default)]
pub struct BuildExtraOptions {
    pub pack_mode_override: Option<PackMode>,
    pub chunk_by_scene: bool,
    pub dry_run: bool,
    pub no_cache: bool,
    pub auto_bake_splats: bool,
    pub refine_spxl: bool,
    pub report_path: Option<PathBuf>,
}

#[derive(Copy, Clone, Debug, ValueEnum, PartialEq, Eq)]
pub enum BuildTargetArg {
    Windows,
    #[value(name = "windows-single")]
    WindowsSingle,
    Linux,
    Macos,
    Web,
    #[value(name = "xhs-minitool")]
    XhsMinitool,
    #[value(name = "bilibili-minigame")]
    BilibiliMinigame,
    #[value(name = "bilibili-h5")]
    BilibiliH5,
    Android,
    Ios,
}

impl BuildTargetArg {
    pub fn to_platform(self) -> PlatformKind {
        match self {
            Self::Windows | Self::WindowsSingle => PlatformKind::Windows,
            Self::Linux => PlatformKind::Linux,
            Self::Macos => PlatformKind::MacOs,
            Self::Web | Self::XhsMinitool | Self::BilibiliMinigame | Self::BilibiliH5 => {
                PlatformKind::Web
            }
            Self::Android => PlatformKind::Android,
            Self::Ios => PlatformKind::Ios,
        }
    }

    pub fn preset_key(self) -> &'static str {
        match self {
            Self::Windows | Self::WindowsSingle => "windows",
            Self::Linux => "linux",
            Self::Macos => "macos",
            Self::Web => "web",
            Self::XhsMinitool => "xhs-minitool",
            Self::BilibiliMinigame => "bilibili-minigame",
            Self::BilibiliH5 => "bilibili-h5",
            Self::Android => "android",
            Self::Ios => "ios",
        }
    }

    pub fn template_dir_name(self) -> &'static str {
        match self {
            Self::Windows | Self::WindowsSingle => "windows-x86_64",
            Self::Linux => "linux-x86_64",
            Self::Macos => "macos-aarch64",
            Self::Web | Self::BilibiliH5 => "web-wasm-webgpu",
            Self::XhsMinitool => "xhs-minitool",
            Self::BilibiliMinigame => "bilibili-minigame",
            Self::Android => "android-arm64-v8a",
            Self::Ios => "ios-arm64",
        }
    }
}

#[derive(Subcommand)]
pub enum TemplatesAction {
    /// List installed Export Templates discovered on this machine
    List {
        #[arg(long)]
        templates_dir: Option<PathBuf>,
    },
    /// Verify SHA-256 checksums of all installed Export Templates
    Verify {
        #[arg(long)]
        templates_dir: Option<PathBuf>,
    },
    /// Generate a default `export_presets.ron` in the game project directory
    InitPresets {
        #[arg(long)]
        force: bool,
    },
}

/// Discover Export Templates root directory using Godot-style search precedence:
/// 1. Explicit `--templates-dir`
/// 2. `SPLAX_TEMPLATES_DIR` environment variable
/// 3. `<splax exe dir>/../templates` or `<splax exe dir>/templates`
/// 4. `<cwd>/dist/templates`
/// 5. `~/.splax/templates/<engine_version>`
pub fn resolve_templates_root(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.is_dir() {
            return Some(p.to_path_buf());
        }
    }
    if let Ok(env_dir) = std::env::var("SPLAX_TEMPLATES_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for cand in [
                dir.join("templates"),
                dir.join("..").join("templates"),
                dir.join("..").join("..").join("dist").join("templates"),
            ] {
                if cand.is_dir() {
                    return Some(cand);
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cand = cwd.join("dist").join("templates");
        if cand.is_dir() {
            return Some(cand);
        }
    }
    if let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")) {
        let cand = PathBuf::from(home)
            .join(".splax")
            .join("templates")
            .join(ENGINE_VERSION_STR);
        if cand.is_dir() {
            return Some(cand);
        }
    }
    None
}

fn find_sibling_player(target: BuildTargetArg) -> Option<PathBuf> {
    let fname = match target {
        BuildTargetArg::Windows | BuildTargetArg::WindowsSingle => "splax-player.exe",
        BuildTargetArg::Linux | BuildTargetArg::Macos => "splax-player",
        _ => return None,
    };
    let exe = std::env::current_exe().ok()?;
    let cand = exe.parent()?.join(fname);
    if cand.is_file() {
        Some(cand)
    } else {
        None
    }
}

#[cfg(unix)]
fn mark_executable(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = std::fs::metadata(path)
        .map_err(|e| format!("Failed reading metadata for '{}': {e}", path.display()))?
        .permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(path, perms)
        .map_err(|e| format!("Failed setting +x on '{}': {e}", path.display()))
}

#[cfg(not(unix))]
fn mark_executable(_path: &Path) -> Result<(), String> {
    Ok(())
}

fn read_template_with_fallback(primary: &Path, fallback: Option<&Path>, rel: &str) -> Result<String, String> {
    let p = primary.join(rel);
    if p.is_file() {
        return std::fs::read_to_string(&p)
            .map_err(|e| format!("Failed reading template '{}': {e}", p.display()));
    }
    if let Some(fb) = fallback {
        let p2 = fb.join(rel);
        if p2.is_file() {
            return std::fs::read_to_string(&p2)
                .map_err(|e| format!("Failed reading fallback template '{}': {e}", p2.display()));
        }
    }
    Err(format!("Missing template file '{rel}' in '{}'", primary.display()))
}

fn find_repo_templates_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit {
        candidates.push(p.to_path_buf());
    }
    if let Ok(env_dir) = std::env::var("SPLAX_TEMPLATES_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            candidates.push(p);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("templates"));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for rel in ["../templates", "templates", "../../templates", "../../../templates"] {
                candidates.push(dir.join(rel));
            }
        }
    }
    // Prefer a templates directory that contains SplaX Lite / social / shell assets
    for cand in &candidates {
        if cand.join("web_lite/splax_lite_webgl.js").is_file()
            || cand.join("web_shell").is_dir()
            || cand.join("mobile").is_dir()
        {
            return Some(cand.clone());
        }
    }
    candidates.into_iter().find(|c| c.is_dir())
}

fn sanitize_filename(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "SplaXGame".to_string()
    } else {
        s
    }
}

fn render_template_string(tmpl: &str, vars: &[(&str, &str)]) -> String {
    let mut out = tmpl.to_string();
    for (k, v) in vars {
        out = out.replace(&format!("{{{{{k}}}}}"), v);
    }
    out
}

fn write_gzip_sidecar(src: &Path) -> Result<u64, String> {
    let raw = std::fs::read(src).map_err(|e| e.to_string())?;
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(&raw).map_err(|e| e.to_string())?;
    let gz = enc.finish().map_err(|e| e.to_string())?;
    let mut gz_path = src.as_os_str().to_os_string();
    gz_path.push(".gz");
    std::fs::write(&gz_path, &gz).map_err(|e| e.to_string())?;
    Ok(gz.len() as u64)
}

fn copy_dir_all(src: &Path, dst: &Path) -> Result<Vec<String>, String> {
    let mut copied = Vec::new();
    std::fs::create_dir_all(dst).map_err(|e| e.to_string())?;
    for ent in std::fs::read_dir(src).map_err(|e| e.to_string())? {
        let ent = ent.map_err(|e| e.to_string())?;
        let p = ent.path();
        let target = dst.join(ent.file_name());
        if p.is_dir() {
            copied.extend(copy_dir_all(&p, &target)?);
        } else if p.is_file() {
            std::fs::copy(&p, &target).map_err(|e| e.to_string())?;
            copied.push(target.display().to_string());
        }
    }
    Ok(copied)
}

pub fn run_pack_action(
    project: Option<&Path>,
    action: &PackAction,
) -> Result<serde_json::Value, String> {
    match action {
        PackAction::Analyze {
            target,
            pack_mode,
            chunk_by_scene,
            top,
            out,
        } => {
            let ctx = ProjectContext::discover(project)?;
            let root = ctx
                .vfs
                .project_root()
                .ok_or_else(|| "Cannot analyze an already-packed .splaxpak".to_string())?
                .to_path_buf();
            let presets = ExportPresetsFile::load_or_default(&root)?;
            let mut report = analyze_project_pack(
                &ctx,
                &presets,
                target.to_platform(),
                target.preset_key(),
                pack_mode.map(|m| m.to_pack_mode()),
                if *chunk_by_scene {
                    Some(ChunkStrategy::ByScene)
                } else {
                    None
                },
            )?;
            report.top_kept_files.truncate((*top).max(1));
            let val = serde_json::to_value(&report).map_err(|e| e.to_string())?;
            if let Some(out_path) = out {
                if let Some(p) = out_path.parent() {
                    if !p.as_os_str().is_empty() {
                        let _ = std::fs::create_dir_all(p);
                    }
                }
                std::fs::write(out_path, serde_json::to_string_pretty(&val).unwrap())
                    .map_err(|e| format!("Failed writing analysis report: {e}"))?;
            }
            Ok(val)
        }
    }
}

pub fn run_smart_pack(
    project: Option<&Path>,
    out_pak: &Path,
    mode_override: Option<PackMode>,
    no_cache: bool,
) -> Result<serde_json::Value, String> {
    let ctx = ProjectContext::discover(project)?;
    let root = ctx
        .vfs
        .project_root()
        .ok_or_else(|| "Cannot pack an already-packed .splaxpak".to_string())?
        .to_path_buf();
    let presets = ExportPresetsFile::load_or_default(&root)?;
    let analysis = analyze_project_pack(
        &ctx,
        &presets,
        PlatformKind::current(),
        PlatformKind::current().as_str(),
        mode_override,
        None,
    )?;
    let cache_dir = if !no_cache && presets.common.incremental_cache {
        Some(root.join(".splax/cook_cache/pack"))
    } else {
        None
    };
    let opts = SplaxPakCookOptions {
        explicit_files: Some(analysis.kept_files.clone()),
        deduplicate_blobs: presets.common.deduplicate_blobs,
        compression_level: presets.common.compression.level(),
        cache_dir,
        strip_ron_comments: presets.common.strip_ron_comments,
        target_label: Some(PlatformKind::current().as_str().to_string()),
        app_version: Some(presets.common.version.clone()),
        format_version: 2,
        ..Default::default()
    };
    let rep = pack_directory_with_options(&root, out_pak, &opts)?;
    Ok(serde_json::json!({
        "pak": rep,
        "culling": {
            "mode": analysis.mode,
            "kept_count": analysis.kept_files.len(),
            "culled_count": analysis.culled_files.len(),
            "culled_bytes": analysis.culled_bytes,
            "missing_refs": analysis.missing_refs,
            "dynamic_ref_warnings": analysis.dynamic_ref_warnings,
        }
    }))
}

#[allow(clippy::too_many_arguments)]
pub fn run_build(
    project: Option<&Path>,
    target: BuildTargetArg,
    preset_name: Option<&str>,
    out_dir_opt: Option<&Path>,
    templates_dir: Option<&Path>,
    dev_mode: bool,
    embed_pak_flag: bool,
    extra: BuildExtraOptions,
) -> Result<serde_json::Value, String> {
    let ctx = ProjectContext::discover(project)?;
    let root = ctx
        .vfs
        .project_root()
        .ok_or_else(|| "Cannot build from an already-packed .splaxpak; point --project at source directory".to_string())?
        .to_path_buf();

    let presets = ExportPresetsFile::load_or_default(&root)?;
    let platform = target.to_platform();
    let preset = presets.preset_for(platform, preset_name.or(Some(target.preset_key())));
    let app_name = presets.resolved_app_name(&ctx.manifest.name);
    let exec_slug = sanitize_filename(&app_name);
    let app_id = presets.resolved_app_id(&ctx.manifest.name);

    let chunk_override = if extra.chunk_by_scene {
        Some(ChunkStrategy::ByScene)
    } else {
        None
    };
    let analysis = analyze_project_pack(
        &ctx,
        &presets,
        platform,
        target.preset_key(),
        extra.pack_mode_override,
        chunk_override,
    )?;

    if extra.dry_run {
        let payload = serde_json::json!({
            "dry_run": true,
            "target": target.preset_key(),
            "app_name": app_name,
            "app_id": app_id,
            "version": presets.common.version,
            "analysis": analysis,
        });
        if let Some(ref rpath) = extra.report_path {
            if let Some(p) = rpath.parent() {
                if !p.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(p);
                }
            }
            std::fs::write(rpath, serde_json::to_string_pretty(&payload).unwrap())
                .map_err(|e| format!("Failed writing build report: {e}"))?;
        }
        return Ok(payload);
    }

    let default_subdir = match target {
        BuildTargetArg::WindowsSingle => "windows-single",
        BuildTargetArg::XhsMinitool => "xhs-minitool",
        BuildTargetArg::BilibiliMinigame => "bilibili-minigame",
        BuildTargetArg::BilibiliH5 => "bilibili-h5",
        _ => platform.as_str(),
    };
    let out_dir = out_dir_opt
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("dist").join(default_subdir));
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Failed creating output dir '{}': {e}", out_dir.display()))?;

    // Fast path for SplaX Lite social targets (zero WASM, compile-time Luau -> static JS AOT + tree-shaken scripts)
    if matches!(target, BuildTargetArg::XhsMinitool | BuildTargetArg::BilibiliMinigame) {
        let res = run_lite_social_build(
            &ctx,
            target,
            &presets,
            &preset,
            &analysis,
            &app_name,
            &exec_slug,
            &app_id,
            &out_dir,
            templates_dir,
            extra.refine_spxl,
        )?;
        if let Some(ref rpath) = extra.report_path {
            let _ = std::fs::write(rpath, serde_json::to_string_pretty(&res).unwrap());
        }
        return Ok(res);
    }

    // 1. Prepare L1/L2/L3 cooking pipeline (cache, L2 texture downscaling, optional auto-bake SDFs)
    let mut warnings: Vec<String> = Vec::new();
    for mr in &analysis.missing_refs {
        warnings.push(format!(
            "Missing asset reference '{}' from '{}'",
            mr.ref_uri, mr.from_file
        ));
    }
    for dw in &analysis.dynamic_ref_warnings {
        warnings.push(format!(
            "Dynamic path in '{}:{}': {} ({})",
            dw.file, dw.line, dw.snippet, dw.suggestion
        ));
    }

    let cache_dir = if !extra.no_cache && presets.common.incremental_cache {
        Some(root.join(".splax/cook_cache").join(target.preset_key()))
    } else {
        None
    };

    let mut cooked_overrides: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let max_texture_dim = match &preset {
        ExportPreset::Desktop(d) => d.max_texture_dim,
        ExportPreset::Web(w) => w.max_texture_dim,
        ExportPreset::Mobile(m) => m.max_texture_dim,
        ExportPreset::BilibiliH5(b) => b.web.max_texture_dim,
        _ => None,
    };
    let tex_cook: TextureCookReport = if let Some(max_dim) = max_texture_dim {
        cook_platform_textures(
            &root,
            &analysis.kept_files,
            max_dim,
            cache_dir.as_deref(),
            &mut cooked_overrides,
        )
    } else {
        TextureCookReport::default()
    };

    let mut base_files = analysis.base_files.clone();
    let mut auto_bake_rep = AutoBakeReport::default();
    if extra.auto_bake_splats {
        auto_bake_rep = cook_auto_bake_heavy_sdfs(
            &ctx,
            &analysis.unbaked_sdf_scenes,
            1,
            &mut cooked_overrides,
            &mut base_files,
        )?;
    } else {
        for us in &analysis.unbaked_sdf_scenes {
            if us.unbaked_count >= 200 {
                warnings.push(format!(
                    "Scene '{}' has {} unbaked ProceduralSdfComp entities; pass `--auto-bake-splats` or run `splax scene bake-splats`.",
                    us.scene, us.unbaked_count
                ));
            }
        }
    }

    // 2. Cook `.splaxpak` v2 (base + optional L3 chunks) with tree-shaking, dedup, smart bypass & incremental cache
    let mut overrides = presets.common.shipping_overrides.clone();
    if dev_mode {
        overrides.allow_cheats = true;
        overrides.ipc_enabled = !matches!(target, BuildTargetArg::Web | BuildTargetArg::BilibiliH5);
    }
    if matches!(target, BuildTargetArg::Web | BuildTargetArg::BilibiliH5) {
        overrides.ipc_enabled = false;
        overrides.log_to_file = Some(false);
    }

    let cook_opts = SplaxPakCookOptions {
        explicit_files: Some(base_files),
        cooked_overrides: cooked_overrides.clone(),
        include_globs: presets.common.include_globs.clone(),
        exclude_globs: presets.common.exclude_globs.clone(),
        shipping_overrides: Some(overrides),
        strip_ron_comments: presets.common.strip_ron_comments,
        deduplicate_blobs: presets.common.deduplicate_blobs,
        compression_level: if dev_mode {
            1
        } else {
            presets.common.compression.level()
        },
        cache_dir: cache_dir.clone(),
        target_label: Some(target.preset_key().to_string()),
        app_version: Some(presets.common.version.clone()),
        format_version: 2,
    };

    let pak_out = match target {
        BuildTargetArg::Android => out_dir.join("app/src/main/assets/game.splaxpak"),
        BuildTargetArg::Ios => out_dir.join("Resources/game.splaxpak"),
        BuildTargetArg::Macos => out_dir.join(format!("{exec_slug}.app/Contents/Resources/game.splaxpak")),
        _ => out_dir.join("game.splaxpak"),
    };
    let pak_report = pack_directory_with_options(&root, &pak_out, &cook_opts)?;

    let tpl_root = resolve_templates_root(templates_dir);
    let target_tpl_dir = tpl_root
        .as_ref()
        .map(|r| r.join(target.template_dir_name()))
        .filter(|d| d.is_dir());

    let mut artifacts: Vec<String> = vec![pak_out.display().to_string()];
    let mut template_used: Option<String> = target_tpl_dir.as_ref().map(|d| d.display().to_string());

    // L3 Multi-Pak Chunking: emit `chunks/chunk_<name>.splaxpak` + `chunks.manifest.json` alongside base pak
    let mut chunk_manifest_opt: Option<ChunkManifest> = None;
    if !analysis.chunks.is_empty() {
        let pak_dir = pak_out.parent().unwrap_or(&out_dir);
        let chunks_dir = pak_dir.join("chunks");
        std::fs::create_dir_all(&chunks_dir).map_err(|e| e.to_string())?;
        let mut manifest_entries = Vec::new();
        for ch in &analysis.chunks {
            let rel_chunk_file = format!("chunks/chunk_{}.splaxpak", ch.name);
            let chunk_out = pak_dir.join(&rel_chunk_file);
            let ch_opts = SplaxPakCookOptions {
                explicit_files: Some(ch.files.clone()),
                cooked_overrides: cooked_overrides.clone(),
                shipping_overrides: None,
                strip_ron_comments: presets.common.strip_ron_comments,
                deduplicate_blobs: presets.common.deduplicate_blobs,
                compression_level: cook_opts.compression_level,
                cache_dir: cache_dir.clone(),
                target_label: Some(format!("{}:chunk:{}", target.preset_key(), ch.name)),
                app_version: Some(presets.common.version.clone()),
                format_version: 2,
                ..Default::default()
            };
            let crep = pack_directory_with_options(&root, &chunk_out, &ch_opts)?;
            artifacts.push(chunk_out.display().to_string());
            manifest_entries.push(ChunkManifestEntry {
                name: ch.name.clone(),
                entry_scene: ch.entry_scene.clone(),
                file: rel_chunk_file,
                sha256: crep.pak_sha256,
                packed_bytes: crep.packed_bytes,
                file_count: crep.file_count,
                preload: ch.preload,
                files: ch.files.clone(),
            });
        }
        let cm = ChunkManifest {
            schema_version: 1,
            base_file: "game.splaxpak".to_string(),
            base_sha256: pak_report.pak_sha256.clone(),
            base_bytes: pak_report.packed_bytes,
            chunks: manifest_entries,
        };
        let cm_path = pak_dir.join(CHUNKS_MANIFEST_FILENAME);
        std::fs::write(&cm_path, serde_json::to_string_pretty(&cm).unwrap())
            .map_err(|e| e.to_string())?;
        artifacts.push(cm_path.display().to_string());
        chunk_manifest_opt = Some(cm);
    }

    match target {
        BuildTargetArg::Web | BuildTargetArg::BilibiliH5 => {
            let (web_cfg, bili_h5_cfg) = match (&target, preset) {
                (BuildTargetArg::BilibiliH5, ExportPreset::BilibiliH5(b)) => (b.web.clone(), Some(b)),
                (BuildTargetArg::BilibiliH5, _) => {
                    let b = BilibiliH5Preset::default();
                    (b.web.clone(), Some(b))
                }
                (_, ExportPreset::Web(w)) => (w, None),
                _ => (WebPreset::default(), None),
            };
            let tpl_dir = target_tpl_dir.ok_or_else(|| {
                "WebGPU Export Template ('web-wasm-webgpu') not found. Build it once with `cargo xtask build-template --target web-webgpu` or pass --templates-dir.".to_string()
            })?;
            let repo_tpl_root = find_repo_templates_dir(templates_dir);

            // Copy wasm + JS runtime + luau_bridge + optional luau_vm.wasm
            for fname in [
                "splax_player_web.js",
                "splax_player_web_bg.wasm",
                "boot.js",
                "luau_bridge.js",
                "luau_vm.js",
                "luau_vm.wasm",
            ] {
                // Prefer fresher repo web_shell/boot.js when building bilibili-h5 fallback support
                let repo_override = if fname == "boot.js" && target == BuildTargetArg::BilibiliH5 {
                    repo_tpl_root
                        .as_ref()
                        .map(|r| r.join("web_shell/boot.js"))
                        .filter(|p| p.is_file())
                } else {
                    None
                };
                let src = repo_override.unwrap_or_else(|| tpl_dir.join(fname));
                if src.is_file() {
                    let dst = out_dir.join(fname);
                    std::fs::copy(&src, &dst)
                        .map_err(|e| format!("Failed copying '{}': {e}", src.display()))?;
                    artifacts.push(dst.display().to_string());
                } else if fname == "splax_player_web.js" || fname == "splax_player_web_bg.wasm" {
                    return Err(format!(
                        "WebGPU template '{}' missing required file '{fname}'",
                        tpl_dir.display()
                    ));
                }
            }

            // Copy web shell fonts (e.g. `fonts/SmileySans-Oblique.woff2` + OFL-1.1 license)
            let tpl_fonts = tpl_dir.join("fonts");
            if tpl_fonts.is_dir() {
                let copied = copy_dir_all(&tpl_fonts, &out_dir.join("fonts"))?;
                artifacts.extend(copied);
            }

            // Optional Bilibili H5 live danmaku bridge & WebGL2 Lite fallback assets
            let mut extra_scripts: Vec<String> = Vec::new();
            let mut fallback_lite_enabled = false;
            if let Some(ref bcfg) = bili_h5_cfg {
                if bcfg.fallback_lite_preview {
                    if let Some(ref rtpl) = repo_tpl_root {
                        let lite_js = rtpl.join("web_lite/splax_lite_webgl.js");
                        if lite_js.is_file() {
                            if let Ok(bake) = bake_project_to_spxlite_with_options(
                                &ctx,
                                bcfg.fallback_max_splats,
                                extra.refine_spxl,
                            ) {
                                let data_js = render_spxlite_data_js(&bake);
                                let data_dst = out_dir.join("scene_data.js");
                                std::fs::write(&data_dst, data_js).map_err(|e| e.to_string())?;
                                artifacts.push(data_dst.display().to_string());

                                let filtered_luau = filter_luau_sources_by_analysis(&bake.luau_sources, &analysis);
                                let aot = transpile_project_scripts_to_static_js(&filtered_luau)?;
                                warnings.extend(aot.warnings);
                                let aot_dst = out_dir.join("luau_aot_bundle.js");
                                std::fs::write(&aot_dst, aot.js_source).map_err(|e| e.to_string())?;
                                artifacts.push(aot_dst.display().to_string());

                                let lite_dst = out_dir.join("splax_lite_webgl.js");
                                std::fs::copy(&lite_js, &lite_dst).map_err(|e| e.to_string())?;
                                artifacts.push(lite_dst.display().to_string());

                                extra_scripts.push("  <script src=\"./scene_data.js\"></script>".into());
                                extra_scripts.push("  <script src=\"./luau_aot_bundle.js\"></script>".into());
                                extra_scripts.push("  <script src=\"./splax_lite_webgl.js\"></script>".into());
                                fallback_lite_enabled = true;
                            }
                        }
                    }
                }
                if bcfg.enable_live_bridge {
                    if let Some(ref rtpl) = repo_tpl_root {
                        let live_js = rtpl.join("bilibili_h5/bili_live_bridge.js");
                        if live_js.is_file() {
                            let dst = out_dir.join("bili_live_bridge.js");
                            std::fs::copy(&live_js, &dst).map_err(|e| e.to_string())?;
                            artifacts.push(dst.display().to_string());
                            extra_scripts.push("  <script src=\"./bili_live_bridge.js\"></script>".into());
                        }
                    }
                }
            }

            // Render external `boot_config.js` (strict CSP, zero inline <script>) & `index.html`
            let canvas_style = match web_cfg.canvas_mode {
                CanvasMode::ResponsiveFill => "width: 100%; height: 100%;".to_string(),
                CanvasMode::FixedAspect(w, h) => {
                    format!("max-width: 100%; max-height: 100%; aspect-ratio: {w} / {h}; width: 100%;")
                }
                CanvasMode::FixedSize(w, h) => format!("width: {w}px; height: {h}px;"),
            };
            let boot_cfg = serde_json::json!({
                "app_name": app_name,
                "version": presets.common.version,
                "pak_name": "game.splaxpak",
                "pak_sha256": pak_report.pak_sha256,
                "pak_bytes": pak_report.packed_bytes,
                "free_orbit_camera": ctx.manifest.shipping.free_orbit_camera,
                "quality_tier": web_cfg.quality_tier,
                "touch_controls": web_cfg.touch_controls,
                "include_luau_sidecar": web_cfg.include_luau_sidecar.unwrap_or(true),
                "has_luau_wasm": out_dir.join("luau_vm.wasm").is_file() && out_dir.join("luau_vm.js").is_file(),
                "dev_telemetry": dev_mode,
                "background_hex": web_cfg.background_hex,
                "fallback_lite_preview": fallback_lite_enabled,
                "fallback_pixel_scale": 2,
                "platform_channel": if target == BuildTargetArg::BilibiliH5 { "bilibili-h5" } else { "web" },
            });
            let boot_cfg_js = format!(
                "// Auto-generated external SplaX boot config (zero inline script)\nwindow.__SPLAX_BOOT_CONFIG = {};\n",
                serde_json::to_string_pretty(&boot_cfg).unwrap()
            );
            let boot_cfg_path = out_dir.join("boot_config.js");
            std::fs::write(&boot_cfg_path, boot_cfg_js).map_err(|e| e.to_string())?;
            artifacts.push(boot_cfg_path.display().to_string());

            // Prefer repo's CSP-clean index.html.tmpl when available for bilibili-h5
            let tmpl_src = if target == BuildTargetArg::BilibiliH5 {
                let repo_html = repo_tpl_root
                    .as_ref()
                    .map(|r| r.join("web_shell/index.html.tmpl"))
                    .filter(|p| p.is_file());
                if let Some(p) = repo_html {
                    std::fs::read_to_string(p).map_err(|e| e.to_string())?
                } else {
                    std::fs::read_to_string(tpl_dir.join("index.html.tmpl"))
                        .map_err(|e| format!("Missing index.html.tmpl in Web template: {e}"))?
                }
            } else {
                std::fs::read_to_string(tpl_dir.join("index.html.tmpl"))
                    .map_err(|e| format!("Missing index.html.tmpl in Web template: {e}"))?
            };
            let extra_scripts_html = extra_scripts.join("\n");
            let rendered_html = render_template_string(
                &tmpl_src,
                &[
                    ("TITLE", &app_name),
                    ("CANVAS_BG", &web_cfg.background_hex),
                    ("CANVAS_STYLE", &canvas_style),
                    ("PAK_NAME", "game.splaxpak"),
                    ("BOOT_CONFIG_JSON", &boot_cfg.to_string()),
                    ("EXTRA_SCRIPTS", &extra_scripts_html),
                ],
            );
            let html_path = out_dir.join("index.html");
            std::fs::write(&html_path, rendered_html).map_err(|e| e.to_string())?;
            artifacts.push(html_path.display().to_string());

            // Write `game.splaxpak.meta.json` for browser progress & cache busting
            let meta_path = out_dir.join("game.splaxpak.meta.json");
            let meta_json = serde_json::json!({
                "file": "game.splaxpak",
                "format_version": pak_report.format_version,
                "file_count": pak_report.file_count,
                "packed_bytes": pak_report.packed_bytes,
                "raw_bytes": pak_report.raw_bytes,
                "sha256": pak_report.pak_sha256,
            });
            std::fs::write(&meta_path, serde_json::to_string_pretty(&meta_json).unwrap())
                .map_err(|e| e.to_string())?;
            artifacts.push(meta_path.display().to_string());

            // Optional `.gz` pre-compression for fast static hosting (CDN / `splax serve`)
            if web_cfg.precompress_gzip {
                for fname in ["splax_player_web_bg.wasm", "game.splaxpak", "splax_player_web.js"] {
                    let p = out_dir.join(fname);
                    if p.is_file() {
                        if write_gzip_sidecar(&p).is_ok() {
                            artifacts.push(format!("{}.gz", p.display()));
                        }
                    }
                }
            }
        }
        BuildTargetArg::XhsMinitool | BuildTargetArg::BilibiliMinigame => {
            unreachable!("handled by run_lite_social_build")
        }
        BuildTargetArg::Windows | BuildTargetArg::WindowsSingle | BuildTargetArg::Linux => {
            let desk_cfg = match preset {
                ExportPreset::Desktop(d) => d,
                _ => DesktopPreset::default(),
            };
            let is_win = matches!(target, BuildTargetArg::Windows | BuildTargetArg::WindowsSingle);
            let ext = if is_win { ".exe" } else { "" };
            let tpl_bin = target_tpl_dir
                .as_ref()
                .map(|d| d.join(format!("splax-player{ext}")))
                .filter(|p| p.is_file())
                .or_else(|| find_sibling_player(target));

            if let Some(src_bin) = tpl_bin {
                template_used = Some(src_bin.display().to_string());
                let out_exe = out_dir.join(format!("{exec_slug}{ext}"));
                let do_embed = target == BuildTargetArg::WindowsSingle
                    || embed_pak_flag
                    || desk_cfg.embed_pak_in_exe;
                if do_embed {
                    embed_splaxpak_into_executable(&src_bin, &pak_out, &out_exe)?;
                    let _ = std::fs::remove_file(&pak_out);
                    artifacts.retain(|a| a != &pak_out.display().to_string());
                    mark_executable(&out_exe)?;
                    artifacts.push(out_exe.display().to_string());
                } else {
                    std::fs::copy(&src_bin, &out_exe)
                        .map_err(|e| format!("Failed copying player binary: {e}"))?;
                    mark_executable(&out_exe)?;
                    artifacts.push(out_exe.display().to_string());
                }
            } else {
                warnings.push(format!(
                    "No prebuilt {} player template found; exported cooked `game.splaxpak` only. Build template via `cargo xtask build-template --target {}`.",
                    platform.as_str(),
                    if is_win { "windows-x64" } else { "linux-x64" }
                ));
            }
        }
        BuildTargetArg::Macos => {
            let app_root = out_dir.join(format!("{exec_slug}.app/Contents"));
            std::fs::create_dir_all(app_root.join("MacOS")).map_err(|e| e.to_string())?;
            let plist = format!(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>{app_name}</string>
  <key>CFBundleIdentifier</key><string>{app_id}</string>
  <key>CFBundleExecutable</key><string>{exec_slug}</string>
  <key>CFBundleShortVersionString</key><string>{}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
"#,
                presets.common.version
            );
            let plist_path = app_root.join("Info.plist");
            std::fs::write(&plist_path, plist).map_err(|e| e.to_string())?;
            artifacts.push(plist_path.display().to_string());
            if let Some(src_bin) = target_tpl_dir
                .as_ref()
                .map(|d| d.join("splax-player"))
                .filter(|p| p.is_file())
            {
                let dst = app_root.join("MacOS").join(&exec_slug);
                std::fs::copy(&src_bin, &dst).map_err(|e| e.to_string())?;
                mark_executable(&dst)?;
                artifacts.push(dst.display().to_string());
            } else {
                warnings.push("macOS `splax-player` binary template not found on this host; generated `.app` bundle + `Info.plist` + `game.splaxpak`.".into());
            }
        }
        BuildTargetArg::Android => {
            let mob_cfg = match preset {
                ExportPreset::Mobile(m) => m,
                _ => MobilePreset::default(),
            };
            let repo_android_shell = find_repo_templates_dir(templates_dir).map(|d| d.join("mobile/android"));
            let shell_src = target_tpl_dir
                .as_ref()
                .map(|d| d.join("gradle_shell"))
                .filter(|d| d.is_dir())
                .or_else(|| repo_android_shell.clone())
                .ok_or_else(|| "Android Gradle shell template not found".to_string())?;

            // Copy jniLibs first so Gradle abiFilters matches every staged ABI (e.g. arm64-v8a + x86_64)
            let mut staged_abis: Vec<String> = Vec::new();
            if let Some(jni_src) = target_tpl_dir
                .as_ref()
                .map(|d| d.join("jniLibs"))
                .filter(|d| d.is_dir())
            {
                if let Ok(rd) = std::fs::read_dir(&jni_src) {
                    for ent in rd.flatten() {
                        if ent.path().is_dir() {
                            if let Some(name) = ent.file_name().to_str() {
                                staged_abis.push(name.to_string());
                            }
                        }
                    }
                }
                staged_abis.sort();
                let copied = copy_dir_all(&jni_src, &out_dir.join("app/src/main/jniLibs"))?;
                artifacts.extend(copied);
            } else {
                warnings.push("Prebuilt Android `libsplax_player_mobile.so` not found in template; Gradle project scaffolded and ready for `cargo xtask build-template --target android-arm64`.".into());
            }
            if staged_abis.is_empty() {
                staged_abis.push("arm64-v8a".to_string());
            }
            let abi_filters_kt = staged_abis
                .iter()
                .map(|a| format!("\"{a}\""))
                .collect::<Vec<_>>()
                .join(", ");

            let orientation = match mob_cfg.orientation {
                ScreenOrientation::Landscape => "sensorLandscape",
                ScreenOrientation::Portrait => "sensorPortrait",
                ScreenOrientation::Auto => "unspecified",
            };
            let min_sdk_s = mob_cfg.min_sdk.to_string();
            let target_sdk_s = mob_cfg.target_sdk.to_string();
            let vars = [
                ("APP_NAME", app_name.as_str()),
                ("APP_ID", app_id.as_str()),
                ("VERSION", presets.common.version.as_str()),
                ("MIN_SDK", min_sdk_s.as_str()),
                ("TARGET_SDK", target_sdk_s.as_str()),
                ("ORIENTATION", orientation),
                ("ABI_FILTERS", abi_filters_kt.as_str()),
            ];
            let app_id_path = app_id.replace('.', "/");
            let activity_out = format!("app/src/main/java/{app_id_path}/SplaXGameActivity.java");
            for (rel_in, rel_out) in [
                ("settings.gradle.kts.tmpl", "settings.gradle.kts"),
                ("gradle.properties.tmpl", "gradle.properties"),
                ("app/build.gradle.kts.tmpl", "app/build.gradle.kts"),
                ("app/src/main/AndroidManifest.xml.tmpl", "app/src/main/AndroidManifest.xml"),
                ("app/src/main/java/SplaXGameActivity.java.tmpl", activity_out.as_str()),
            ] {
                let txt = read_template_with_fallback(
                    &shell_src,
                    repo_android_shell.as_deref(),
                    rel_in,
                )?;
                let rendered = render_template_string(&txt, &vars);
                let dst = out_dir.join(rel_out);
                if let Some(p) = dst.parent() {
                    std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                std::fs::write(&dst, rendered).map_err(|e| e.to_string())?;
                artifacts.push(dst.display().to_string());
            }
        }
        BuildTargetArg::Ios => {
            let mob_cfg = match preset {
                ExportPreset::Mobile(m) => m,
                _ => MobilePreset::default(),
            };
            let repo_ios_shell = find_repo_templates_dir(templates_dir).map(|d| d.join("mobile/ios"));
            let shell_src = target_tpl_dir
                .as_ref()
                .map(|d| d.join("xcode_shell"))
                .filter(|d| d.is_dir())
                .or_else(|| repo_ios_shell.clone())
                .ok_or_else(|| "iOS Xcode shell template not found".to_string())?;

            let mut has_xcfw = false;
            if let Some(xcfw_src) = target_tpl_dir
                .as_ref()
                .map(|d| d.join("libsplax_player_mobile.xcframework"))
                .filter(|p| p.is_dir())
            {
                let copied = copy_dir_all(
                    &xcfw_src,
                    &out_dir.join("Libs/libsplax_player_mobile.xcframework"),
                )?;
                artifacts.extend(copied);
                has_xcfw = true;
            } else if let Some(lib_src) = target_tpl_dir
                .as_ref()
                .map(|d| d.join("libsplax_player_mobile.a"))
                .filter(|p| p.is_file())
            {
                let dst = out_dir.join("Libs/libsplax_player_mobile.a");
                if let Some(p) = dst.parent() {
                    std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                std::fs::copy(&lib_src, &dst).map_err(|e| e.to_string())?;
                artifacts.push(dst.display().to_string());
            } else {
                warnings.push("Prebuilt iOS `libsplax_player_mobile.xcframework` / `.a` requires macOS/Xcode; XcodeGen + Swift host + `Resources/game.splaxpak` scaffolded.".into());
            }

            let ios_orient = match mob_cfg.orientation {
                ScreenOrientation::Landscape => "UIInterfaceOrientationLandscapeRight",
                ScreenOrientation::Portrait => "UIInterfaceOrientationPortrait",
                ScreenOrientation::Auto => "UIInterfaceOrientationPortrait",
            };
            let (ios_lib_dep, ios_extra_link) = if has_xcfw {
                (
                    "      - framework: Libs/libsplax_player_mobile.xcframework\n        embed: false",
                    "        OTHER_LDFLAGS:\n          - \"$(inherited)\"\n          - \"-lc++\"",
                )
            } else {
                (
                    "      # Static archive linked via LIBRARY_SEARCH_PATHS + OTHER_LDFLAGS",
                    "        LIBRARY_SEARCH_PATHS:\n          - \"$(inherited)\"\n          - \"$(SRCROOT)/Libs\"\n        OTHER_LDFLAGS:\n          - \"$(inherited)\"\n          - \"-lsplax_player_mobile\"\n          - \"-lc++\"",
                )
            };
            let vars = [
                ("APP_NAME", app_name.as_str()),
                ("EXEC_NAME", exec_slug.as_str()),
                ("APP_ID", app_id.as_str()),
                ("VERSION", presets.common.version.as_str()),
                ("MIN_IOS", mob_cfg.min_ios.as_str()),
                ("IOS_ORIENTATION", ios_orient),
                ("IOS_LIB_DEPENDENCY", ios_lib_dep),
                ("IOS_EXTRA_LINK_SETTINGS", ios_extra_link),
            ];
            for (rel_in, rel_out) in [
                ("Info.plist.tmpl", "Info.plist"),
                ("SplaXHostApp.swift.tmpl", "Sources/SplaXHostApp.swift"),
                ("project.yml.tmpl", "project.yml"),
            ] {
                let txt = read_template_with_fallback(
                    &shell_src,
                    repo_ios_shell.as_deref(),
                    rel_in,
                )?;
                let rendered = render_template_string(&txt, &vars);
                let dst = out_dir.join(rel_out);
                if let Some(p) = dst.parent() {
                    std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                std::fs::write(&dst, rendered).map_err(|e| e.to_string())?;
                artifacts.push(dst.display().to_string());
            }
        }
    }

    let result = serde_json::json!({
        "target": target.preset_key(),
        "app_name": app_name,
        "app_id": app_id,
        "version": presets.common.version,
        "out_dir": out_dir.display().to_string(),
        "template_used": template_used,
        "dev_mode": dev_mode,
        "pak": {
            "format_version": pak_report.format_version,
            "file_count": pak_report.file_count,
            "excluded_count": pak_report.excluded_count,
            "raw_bytes": pak_report.raw_bytes,
            "packed_bytes": pak_report.packed_bytes,
            "sha256": pak_report.pak_sha256,
            "dedup_count": pak_report.dedup_count,
            "dedup_saved_bytes": pak_report.dedup_saved_bytes,
            "cache_hits": pak_report.cache_hits,
            "cache_misses": pak_report.cache_misses,
            "precompressed_bypassed": pak_report.precompressed_bypassed,
            "size_by_extension": pak_report.size_by_extension,
            "size_by_top_dir": pak_report.size_by_top_dir,
            "top_files": pak_report.top_files,
        },
        "culling": {
            "mode": analysis.mode,
            "kept_count": analysis.kept_files.len(),
            "culled_count": analysis.culled_files.len(),
            "culled_bytes": analysis.culled_bytes,
            "missing_refs": analysis.missing_refs.len(),
            "dynamic_ref_warnings": analysis.dynamic_ref_warnings.len(),
        },
        "cooking": {
            "textures": tex_cook,
            "auto_bake": auto_bake_rep,
            "chunks": chunk_manifest_opt,
        },
        "artifacts": artifacts,
        "warnings": warnings,
    });
    if let Some(ref rpath) = extra.report_path {
        if let Some(p) = rpath.parent() {
            if !p.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(p);
            }
        }
        std::fs::write(rpath, serde_json::to_string_pretty(&result).unwrap())
            .map_err(|e| format!("Failed writing build report: {e}"))?;
    }
    Ok(result)
}

fn filter_luau_sources_by_analysis(
    all_luau: &BTreeMap<String, String>,
    analysis: &PackAnalysisReport,
) -> BTreeMap<String, String> {
    if analysis.mode != PackMode::ReachableFromRoots {
        return all_luau.clone();
    }
    let allowed: HashSet<&str> = analysis
        .reachable_luau_modules
        .iter()
        .map(String::as_str)
        .collect();
    all_luau
        .iter()
        .filter(|(k, _)| allowed.contains(k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn run_lite_social_build(
    ctx: &ProjectContext,
    target: BuildTargetArg,
    presets: &ExportPresetsFile,
    preset: &ExportPreset,
    analysis: &PackAnalysisReport,
    app_name: &str,
    exec_slug: &str,
    app_id: &str,
    out_dir: &Path,
    templates_dir: Option<&Path>,
    refine_spxl: bool,
) -> Result<serde_json::Value, String> {
    let repo_tpl_root = find_repo_templates_dir(templates_dir)
        .ok_or_else(|| "Templates directory (`web_lite/`, `xhs_minitool/`, `bilibili_minigame/`) not found; set SPLAX_TEMPLATES_DIR or pass --templates-dir.".to_string())?;
    let lite_player_src = repo_tpl_root.join("web_lite/splax_lite_webgl.js");
    if !lite_player_src.is_file() {
        return Err(format!(
            "Missing SplaX Lite WebGL2 renderer at '{}'",
            lite_player_src.display()
        ));
    }

    let mut artifacts: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    match target {
        BuildTargetArg::XhsMinitool => {
            let cfg = match preset {
                ExportPreset::XhsMiniTool(x) => x.clone(),
                _ => XhsMiniToolPreset::default(),
            };
            let shell_dir = repo_tpl_root.join("xhs_minitool");
            let bake = bake_project_to_spxlite_with_options(ctx, cfg.max_splats, refine_spxl)?;
            let filtered_luau = filter_luau_sources_by_analysis(&bake.luau_sources, analysis);
            let culled_luau_count = bake.luau_sources.len().saturating_sub(filtered_luau.len());
            let aot = transpile_project_scripts_to_static_js(&filtered_luau)?;
            warnings.extend(aot.warnings);

            let bundle_dir = out_dir.join("bundle");
            std::fs::create_dir_all(&bundle_dir).map_err(|e| e.to_string())?;

            // 1. Offline scene data JS (zero fetch, works under connect-src 'none')
            let data_dst = bundle_dir.join("scene_data.js");
            std::fs::write(&data_dst, render_spxlite_data_js(&bake)).map_err(|e| e.to_string())?;
            artifacts.push(data_dst.display().to_string());

            // 2. Compile-time AOT Luau -> static JS (zero eval / zero new Function)
            let aot_dst = bundle_dir.join("luau_aot_bundle.js");
            std::fs::write(&aot_dst, &aot.js_source).map_err(|e| e.to_string())?;
            artifacts.push(aot_dst.display().to_string());

            // 3. External boot_config.js (zero inline script)
            let boot_cfg = serde_json::json!({
                "app_name": app_name,
                "version": presets.common.version,
                "pixel_scale": cfg.pixel_scale,
                "background_hex": cfg.background_hex,
                "enable_xhs_storage": cfg.enable_xhs_storage,
                "platform": "xhs-minitool",
            });
            let boot_dst = bundle_dir.join("boot_config.js");
            std::fs::write(
                &boot_dst,
                format!(
                    "(function(r){{\"use strict\";r.__SPLAX_BOOT_CONFIG={};}})(typeof globalThis!==\"undefined\"?globalThis:window);\n",
                    boot_cfg
                ),
            )
            .map_err(|e| e.to_string())?;
            artifacts.push(boot_dst.display().to_string());

            // 4. Copy pure-JS WebGL2 Lite player + XHS shell assets
            let lite_dst = bundle_dir.join("splax_lite_webgl.js");
            std::fs::copy(&lite_player_src, &lite_dst).map_err(|e| e.to_string())?;
            artifacts.push(lite_dst.display().to_string());
            for fname in ["style.css", "xhs_bridge.js", "app.js"] {
                let dst = bundle_dir.join(fname);
                std::fs::copy(shell_dir.join(fname), &dst)
                    .map_err(|e| format!("Failed copying XHS asset '{fname}': {e}"))?;
                artifacts.push(dst.display().to_string());
            }

            // 5. Render strict-CSP index.html
            let html_tmpl = std::fs::read_to_string(shell_dir.join("index.html.tmpl"))
                .map_err(|e| format!("Missing XHS index.html.tmpl: {e}"))?;
            let px_s = cfg.pixel_scale.to_string();
            let rendered_html = render_template_string(
                &html_tmpl,
                &[("TITLE", app_name), ("PIXEL_SCALE", px_s.as_str())],
            );
            let html_dst = bundle_dir.join("index.html");
            std::fs::write(&html_dst, rendered_html).map_err(|e| e.to_string())?;
            artifacts.push(html_dst.display().to_string());

            // 6. Run Xiaohongshu strict static compliance audit + build upload-ready `.zip`
            let zip_path = out_dir.join(format!("{exec_slug}_xhs_minitool.zip"));
            let audit = audit_and_pack_xhs_minitool(
                &bundle_dir,
                &zip_path,
                cfg.max_zip_mb,
                cfg.warn_zip_mb,
            )?;
            if !audit.passed {
                let summary = audit
                    .errors
                    .iter()
                    .map(|e| format!("[{}] {}: {}", e.rule, e.file, e.detail))
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(format!("Xiaohongshu MiniTool compliance audit failed: {summary}"));
            }
            for w in &audit.warnings {
                warnings.push(format!("[{}] {}", w.rule, w.detail));
            }
            artifacts.push(zip_path.display().to_string());

            Ok(serde_json::json!({
                "target": "xhs-minitool",
                "app_name": app_name,
                "version": presets.common.version,
                "out_dir": out_dir.display().to_string(),
                "zip_path": zip_path.display().to_string(),
                "spxlite": {
                    "splat_count": bake.meta.splat_count,
                    "original_splat_count": bake.meta.original_splat_count,
                    "spxl_bytes": bake.spxl_bytes.len(),
                    "aot_luau_modules": aot.module_names,
                    "culled_luau_modules": culled_luau_count,
                },
                "audit": audit,
                "artifacts": artifacts,
                "warnings": warnings,
            }))
        }
        BuildTargetArg::BilibiliMinigame => {
            let cfg = match preset {
                ExportPreset::BilibiliMiniGame(b) => b.clone(),
                _ => BilibiliMiniGamePreset::default(),
            };
            let shell_dir = repo_tpl_root.join("bilibili_minigame");
            let bake = bake_project_to_spxlite_with_options(ctx, cfg.max_splats, refine_spxl)?;
            let filtered_luau = filter_luau_sources_by_analysis(&bake.luau_sources, analysis);
            let culled_luau_count = bake.luau_sources.len().saturating_sub(filtered_luau.len());
            let aot = transpile_project_scripts_to_static_js(&filtered_luau)?;
            warnings.extend(aot.warnings);

            let bili_app_id = if cfg.app_id.trim().is_empty() || cfg.app_id == "biligame_dev" {
                app_id.to_string()
            } else {
                cfg.app_id.clone()
            };
            let orient = match cfg.orientation {
                ScreenOrientation::Landscape => "landscape",
                ScreenOrientation::Portrait | ScreenOrientation::Auto => "portrait",
            };
            let high_perf = if cfg.high_performance_plus { "true" } else { "false" };

            // 1. Offline scene data JS + optional raw SPXL binary (for CDN offload)
            let data_dst = out_dir.join("scene_data.js");
            std::fs::write(&data_dst, render_spxlite_data_js(&bake)).map_err(|e| e.to_string())?;
            artifacts.push(data_dst.display().to_string());
            if cfg.cdn_data_url.is_some() {
                let raw_dst = out_dir.join("scene.spxlite");
                std::fs::write(&raw_dst, &bake.spxl_bytes).map_err(|e| e.to_string())?;
                artifacts.push(raw_dst.display().to_string());
            }

            // 2. Compile-time AOT Luau -> static JS
            let aot_dst = out_dir.join("luau_aot_bundle.js");
            std::fs::write(&aot_dst, &aot.js_source).map_err(|e| e.to_string())?;
            artifacts.push(aot_dst.display().to_string());

            // 3. Boot config JS
            let boot_cfg = serde_json::json!({
                "app_name": app_name,
                "app_id": bili_app_id,
                "version": presets.common.version,
                "pixel_scale": cfg.pixel_scale,
                "background_hex": cfg.background_hex,
                "cdn_data_url": cfg.cdn_data_url,
                "platform": "bilibili-minigame",
            });
            let boot_dst = out_dir.join("boot_config.js");
            std::fs::write(
                &boot_dst,
                format!(
                    "(function(r){{\"use strict\";r.__SPLAX_BOOT_CONFIG={};}})(typeof globalThis!==\"undefined\"?globalThis:this);\n",
                    boot_cfg
                ),
            )
            .map_err(|e| e.to_string())?;
            artifacts.push(boot_dst.display().to_string());

            // 4. Copy pure-JS WebGL2 Lite player + bl_adapter.js
            let lite_dst = out_dir.join("splax_lite_webgl.js");
            std::fs::copy(&lite_player_src, &lite_dst).map_err(|e| e.to_string())?;
            artifacts.push(lite_dst.display().to_string());

            let adapter_dst = out_dir.join("bl_adapter.js");
            std::fs::copy(shell_dir.join("bl_adapter.js"), &adapter_dst)
                .map_err(|e| e.to_string())?;
            artifacts.push(adapter_dst.display().to_string());

            // 5. Render game.json, game.js, README_DEPLOY.md
            let vars = [
                ("APP_NAME", app_name),
                ("APP_ID", bili_app_id.as_str()),
                ("VERSION", presets.common.version.as_str()),
                ("ORIENTATION", orient),
                ("HIGH_PERF", high_perf),
            ];
            for (rel_in, rel_out) in [
                ("game.json.tmpl", "game.json"),
                ("game.js.tmpl", "game.js"),
                ("README_DEPLOY.md.tmpl", "README_DEPLOY.md"),
            ] {
                let tmpl = std::fs::read_to_string(shell_dir.join(rel_in))
                    .map_err(|e| format!("Failed reading Bilibili template '{rel_in}': {e}"))?;
                let rendered = render_template_string(&tmpl, &vars);
                let dst = out_dir.join(rel_out);
                std::fs::write(&dst, rendered).map_err(|e| e.to_string())?;
                artifacts.push(dst.display().to_string());
            }

            Ok(serde_json::json!({
                "target": "bilibili-minigame",
                "app_name": app_name,
                "app_id": bili_app_id,
                "version": presets.common.version,
                "out_dir": out_dir.display().to_string(),
                "spxlite": {
                    "splat_count": bake.meta.splat_count,
                    "original_splat_count": bake.meta.original_splat_count,
                    "spxl_bytes": bake.spxl_bytes.len(),
                    "aot_luau_modules": aot.module_names,
                    "culled_luau_modules": culled_luau_count,
                },
                "artifacts": artifacts,
                "warnings": warnings,
            }))
        }
        _ => unreachable!(),
    }
}

/// Built-in static WebGPU dev server (`splax serve <dir> --port 8080 [--coop-coep]`).
pub fn run_serve(
    dir: &Path,
    host: &str,
    port: u16,
    coop_coep: bool,
) -> Result<serde_json::Value, String> {
    if !dir.is_dir() {
        return Err(format!("Serve directory '{}' does not exist", dir.display()));
    }
    let root = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let bind_addr = format!("{host}:{port}");
    let server = tiny_http::Server::http(&bind_addr)
        .map_err(|e| format!("Failed to bind HTTP server at {bind_addr}: {e}"))?;
    eprintln!(
        "[splax serve] Serving '{}' at http://{bind_addr}/ (coop_coep={coop_coep}) — Ctrl+C to stop",
        root.display()
    );

    for req in server.incoming_requests() {
        let raw_url = req.url().split('?').next().unwrap_or("/");
        let rel = raw_url.trim_start_matches('/');
        let rel = if rel.is_empty() { "index.html" } else { rel };
        if rel.contains("..") || rel.contains('\\') || rel.contains('\0') {
            let _ = req.respond(tiny_http::Response::from_string("403 Forbidden").with_status_code(403));
            continue;
        }
        let target = root.join(rel);
        let canon = match std::fs::canonicalize(&target) {
            Ok(c) if c.starts_with(&root) && c.is_file() => c,
            _ => {
                let _ = req.respond(tiny_http::Response::from_string("404 Not Found").with_status_code(404));
                continue;
            }
        };

        let accept_gz = req.headers().iter().any(|h| {
            h.field.equiv("Accept-Encoding") && h.value.as_str().to_ascii_lowercase().contains("gzip")
        });
        let gz_cand = PathBuf::from(format!("{}.gz", canon.display()));
        let (serve_path, is_gz) = if accept_gz && gz_cand.is_file() {
            (gz_cand, true)
        } else {
            (canon.clone(), false)
        };

        let bytes = match std::fs::read(&serve_path) {
            Ok(b) => b,
            Err(_) => {
                let _ = req.respond(tiny_http::Response::from_string("500 Read Error").with_status_code(500));
                continue;
            }
        };
        let mime = mime_for_path(&canon);
        let mut resp = tiny_http::Response::from_data(bytes);
        if let Ok(h) = tiny_http::Header::from_bytes(&b"Content-Type"[..], mime.as_bytes()) {
            resp = resp.with_header(h);
        }
        if let Ok(h) = tiny_http::Header::from_bytes(&b"Cache-Control"[..], &b"no-cache"[..]) {
            resp = resp.with_header(h);
        }
        if is_gz {
            if let Ok(h) = tiny_http::Header::from_bytes(&b"Content-Encoding"[..], &b"gzip"[..]) {
                resp = resp.with_header(h);
            }
        }
        if coop_coep {
            if let Ok(h) = tiny_http::Header::from_bytes(&b"Cross-Origin-Opener-Policy"[..], &b"same-origin"[..]) {
                resp = resp.with_header(h);
            }
            if let Ok(h) = tiny_http::Header::from_bytes(&b"Cross-Origin-Embedder-Policy"[..], &b"require-corp"[..]) {
                resp = resp.with_header(h);
            }
        }
        let _ = req.respond(resp);
    }

    Ok(serde_json::json!({ "stopped": true }))
}

fn mime_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("json") => "application/json; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("png") => "image/png",
        Some("svg") => "image/svg+xml",
        Some("ico") => "image/x-icon",
        Some("woff2") => "font/woff2",
        Some("ttf") => "font/ttf",
        Some("otf") => "font/otf",
        Some("splaxpak") => "application/octet-stream",
        _ => "application/octet-stream",
    }
}

pub fn run_templates(
    project: Option<&Path>,
    action: &TemplatesAction,
) -> Result<serde_json::Value, String> {
    match action {
        TemplatesAction::List { templates_dir } => {
            let Some(root) = resolve_templates_root(templates_dir.as_deref()) else {
                return Ok(serde_json::json!({
                    "templates_root": null,
                    "templates": [],
                    "hint": "Run `cargo xtask build-template --target web-webgpu` to stage Export Templates.",
                }));
            };
            let mut list = Vec::new();
            if let Ok(rd) = std::fs::read_dir(&root) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if !p.is_dir() {
                        continue;
                    }
                    let mpath = p.join("template.manifest.json");
                    let manifest_json = std::fs::read_to_string(&mpath)
                        .ok()
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
                    list.push(serde_json::json!({
                        "name": ent.file_name().to_string_lossy(),
                        "path": p.display().to_string(),
                        "has_manifest": mpath.is_file(),
                        "manifest": manifest_json,
                    }));
                }
            }
            Ok(serde_json::json!({
                "templates_root": root.display().to_string(),
                "templates": list,
            }))
        }
        TemplatesAction::Verify { templates_dir } => {
            let root = resolve_templates_root(templates_dir.as_deref())
                .ok_or_else(|| "No Export Templates directory found".to_string())?;
            let mut checked = Vec::new();
            for ent in std::fs::read_dir(&root).map_err(|e| e.to_string())? {
                let ent = ent.map_err(|e| e.to_string())?;
                let p = ent.path();
                let mpath = p.join("template.manifest.json");
                if !mpath.is_file() {
                    continue;
                }
                let txt = std::fs::read_to_string(&mpath).map_err(|e| e.to_string())?;
                let val: serde_json::Value = serde_json::from_str(&txt).map_err(|e| e.to_string())?;
                let mut file_ok = 0usize;
                if let Some(files) = val.get("files").and_then(|v| v.as_object()) {
                    for (rel, meta) in files {
                        let expected = meta.get("sha256").and_then(|v| v.as_str()).unwrap_or("");
                        let bytes = std::fs::read(p.join(rel))
                            .map_err(|e| format!("Missing template file '{rel}': {e}"))?;
                        let actual = sha256_hex(&bytes);
                        if actual != expected {
                            return Err(format!(
                                "Template '{rel}' SHA-256 mismatch: expected {expected}, got {actual}"
                            ));
                        }
                        file_ok += 1;
                    }
                }
                checked.push(serde_json::json!({
                    "template": ent.file_name().to_string_lossy(),
                    "verified_files": file_ok,
                }));
            }
            Ok(serde_json::json!({
                "templates_root": root.display().to_string(),
                "verified": checked,
            }))
        }
        TemplatesAction::InitPresets { force } => {
            let ctx = ProjectContext::discover(project)?;
            let root = ctx
                .vfs
                .project_root()
                .ok_or_else(|| "Cannot write export_presets.ron into a packed .splaxpak".to_string())?;
            let path = root.join(EXPORT_PRESETS_FILENAME);
            if path.is_file() && !force {
                return Err(format!(
                    "'{}' already exists (pass --force to overwrite)",
                    path.display()
                ));
            }
            let mut presets = ExportPresetsFile::default();
            presets.common.app_name = Some(ctx.manifest.name.clone());
            presets.common.app_id = Some(presets.resolved_app_id(&ctx.manifest.name));
            presets.save_ron(&path)?;
            Ok(serde_json::json!({
                "written": path.display().to_string(),
                "app_name": presets.common.app_name,
                "app_id": presets.common.app_id,
            }))
        }
    }
}
