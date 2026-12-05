//! Multi-platform game packaging (`splax build`), Export Templates management (`splax templates`),
//! and built-in WebGPU local preview HTTP server (`splax serve`).

use clap::{Subcommand, ValueEnum};
use engine_core::platform::PlatformKind;
use engine_vfs::{
    CanvasMode, SplaxPakCookOptions, DesktopPreset, ENGINE_VERSION_STR, EXPORT_PRESETS_FILENAME,
    ExportPreset, ExportPresetsFile, MobilePreset, ProjectContext, ScreenOrientation, WebPreset,
    embed_splaxpak_into_executable, pack_directory_with_options, sha256_hex,
};
use flate2::Compression;
use flate2::write::GzEncoder;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Copy, Clone, Debug, ValueEnum, PartialEq, Eq)]
pub enum BuildTargetArg {
    Windows,
    Linux,
    Macos,
    Web,
    Android,
    Ios,
}

impl BuildTargetArg {
    pub fn to_platform(self) -> PlatformKind {
        match self {
            Self::Windows => PlatformKind::Windows,
            Self::Linux => PlatformKind::Linux,
            Self::Macos => PlatformKind::MacOs,
            Self::Web => PlatformKind::Web,
            Self::Android => PlatformKind::Android,
            Self::Ios => PlatformKind::Ios,
        }
    }

    pub fn template_dir_name(self) -> &'static str {
        match self {
            Self::Windows => "windows-x86_64",
            Self::Linux => "linux-x86_64",
            Self::Macos => "macos-aarch64",
            Self::Web => "web-wasm-webgpu",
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
        BuildTargetArg::Windows => "splax-player.exe",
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

fn find_repo_templates_dir() -> Option<PathBuf> {
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("templates").is_dir() {
            return Some(cwd.join("templates"));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for up in ["../..", "../../.."] {
                let cand = dir.join(up).join("templates");
                if cand.is_dir() {
                    return Some(cand);
                }
            }
        }
    }
    None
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

#[allow(clippy::too_many_arguments)]
pub fn run_build(
    project: Option<&Path>,
    target: BuildTargetArg,
    preset_name: Option<&str>,
    out_dir_opt: Option<&Path>,
    templates_dir: Option<&Path>,
    dev_mode: bool,
    embed_pak_flag: bool,
) -> Result<serde_json::Value, String> {
    let ctx = ProjectContext::discover(project)?;
    let root = ctx
        .vfs
        .project_root()
        .ok_or_else(|| "Cannot build from an already-packed .splaxpak; point --project at source directory".to_string())?
        .to_path_buf();

    let presets = ExportPresetsFile::load_or_default(&root)?;
    let platform = target.to_platform();
    let preset = presets.preset_for(platform, preset_name);
    let app_name = presets.resolved_app_name(&ctx.manifest.name);
    let exec_slug = sanitize_filename(&app_name);
    let app_id = presets.resolved_app_id(&ctx.manifest.name);

    let out_dir = out_dir_opt
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("dist").join(platform.as_str()));
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Failed creating output dir '{}': {e}", out_dir.display()))?;

    // 1. Cook `.splaxpak` v2 with glob exclusions, shipping overrides & RON comment stripping
    let mut overrides = presets.common.shipping_overrides.clone();
    if dev_mode {
        overrides.allow_cheats = true;
        overrides.ipc_enabled = target != BuildTargetArg::Web;
    }
    if target == BuildTargetArg::Web {
        overrides.ipc_enabled = false;
        overrides.log_to_file = Some(false);
    }

    let cook_opts = SplaxPakCookOptions {
        include_globs: presets.common.include_globs.clone(),
        exclude_globs: presets.common.exclude_globs.clone(),
        shipping_overrides: Some(overrides),
        strip_ron_comments: presets.common.strip_ron_comments,
        target_label: Some(platform.as_str().to_string()),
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
    let mut warnings: Vec<String> = Vec::new();
    let mut template_used: Option<String> = target_tpl_dir.as_ref().map(|d| d.display().to_string());

    match target {
        BuildTargetArg::Web => {
            let web_cfg = match preset {
                ExportPreset::Web(w) => w,
                _ => WebPreset::default(),
            };
            let tpl_dir = target_tpl_dir.ok_or_else(|| {
                "WebGPU Export Template ('web-wasm-webgpu') not found. Build it once with `cargo xtask build-template --target web-webgpu` or pass --templates-dir.".to_string()
            })?;

            // Copy wasm + JS runtime + luau_bridge + optional luau_vm.wasm
            for fname in [
                "splax_player_web.js",
                "splax_player_web_bg.wasm",
                "boot.js",
                "luau_bridge.js",
                "luau_vm.js",
                "luau_vm.wasm",
            ] {
                let src = tpl_dir.join(fname);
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

            // Render `index.html` from `index.html.tmpl`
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
            });
            let tmpl_src = std::fs::read_to_string(tpl_dir.join("index.html.tmpl"))
                .map_err(|e| format!("Missing index.html.tmpl in Web template: {e}"))?;
            let rendered_html = render_template_string(
                &tmpl_src,
                &[
                    ("TITLE", &app_name),
                    ("CANVAS_BG", &web_cfg.background_hex),
                    ("CANVAS_STYLE", &canvas_style),
                    ("PAK_NAME", "game.splaxpak"),
                    ("BOOT_CONFIG_JSON", &boot_cfg.to_string()),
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
        BuildTargetArg::Windows | BuildTargetArg::Linux => {
            let desk_cfg = match preset {
                ExportPreset::Desktop(d) => d,
                _ => DesktopPreset::default(),
            };
            let ext = if target == BuildTargetArg::Windows { ".exe" } else { "" };
            let tpl_bin = target_tpl_dir
                .as_ref()
                .map(|d| d.join(format!("splax-player{ext}")))
                .filter(|p| p.is_file())
                .or_else(|| find_sibling_player(target));

            if let Some(src_bin) = tpl_bin {
                template_used = Some(src_bin.display().to_string());
                let out_exe = out_dir.join(format!("{exec_slug}{ext}"));
                if embed_pak_flag || desk_cfg.embed_pak_in_exe {
                    embed_splaxpak_into_executable(&src_bin, &pak_out, &out_exe)?;
                    let _ = std::fs::remove_file(&pak_out);
                    artifacts.retain(|a| a != &pak_out.display().to_string());
                    artifacts.push(out_exe.display().to_string());
                } else {
                    std::fs::copy(&src_bin, &out_exe)
                        .map_err(|e| format!("Failed copying player binary: {e}"))?;
                    artifacts.push(out_exe.display().to_string());
                }
            } else {
                warnings.push(format!(
                    "No prebuilt {} player template found; exported cooked `game.splaxpak` only. Build template via `cargo xtask build-template --target {}`.",
                    platform.as_str(),
                    if target == BuildTargetArg::Windows { "windows-x64" } else { "linux-x64" }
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
            let shell_src = target_tpl_dir
                .as_ref()
                .map(|d| d.join("gradle_shell"))
                .filter(|d| d.is_dir())
                .or_else(|| find_repo_templates_dir().map(|d| d.join("mobile/android")))
                .ok_or_else(|| "Android Gradle shell template not found".to_string())?;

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
            ];
            for (rel_in, rel_out) in [
                ("settings.gradle.kts.tmpl", "settings.gradle.kts"),
                ("app/build.gradle.kts.tmpl", "app/build.gradle.kts"),
                ("app/src/main/AndroidManifest.xml.tmpl", "app/src/main/AndroidManifest.xml"),
            ] {
                let txt = std::fs::read_to_string(shell_src.join(rel_in))
                    .map_err(|e| format!("Failed reading Android template '{rel_in}': {e}"))?;
                let rendered = render_template_string(&txt, &vars);
                let dst = out_dir.join(rel_out);
                if let Some(p) = dst.parent() {
                    std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                std::fs::write(&dst, rendered).map_err(|e| e.to_string())?;
                artifacts.push(dst.display().to_string());
            }
            if let Some(jni_src) = target_tpl_dir
                .as_ref()
                .map(|d| d.join("jniLibs"))
                .filter(|d| d.is_dir())
            {
                let copied = copy_dir_all(&jni_src, &out_dir.join("app/src/main/jniLibs"))?;
                artifacts.extend(copied);
            } else {
                warnings.push("Prebuilt Android `libsplax_player_mobile.so` not found in template; Gradle project scaffolded and ready for `cargo xtask build-template --target android-arm64`.".into());
            }
        }
        BuildTargetArg::Ios => {
            let mob_cfg = match preset {
                ExportPreset::Mobile(m) => m,
                _ => MobilePreset::default(),
            };
            let shell_src = target_tpl_dir
                .as_ref()
                .map(|d| d.join("xcode_shell"))
                .filter(|d| d.is_dir())
                .or_else(|| find_repo_templates_dir().map(|d| d.join("mobile/ios")))
                .ok_or_else(|| "iOS Xcode shell template not found".to_string())?;

            let ios_orient = match mob_cfg.orientation {
                ScreenOrientation::Landscape => "UIInterfaceOrientationLandscapeRight",
                ScreenOrientation::Portrait => "UIInterfaceOrientationPortrait",
                ScreenOrientation::Auto => "UIInterfaceOrientationPortrait",
            };
            let vars = [
                ("APP_NAME", app_name.as_str()),
                ("EXEC_NAME", exec_slug.as_str()),
                ("APP_ID", app_id.as_str()),
                ("VERSION", presets.common.version.as_str()),
                ("MIN_IOS", mob_cfg.min_ios.as_str()),
                ("IOS_ORIENTATION", ios_orient),
            ];
            for (rel_in, rel_out) in [
                ("Info.plist.tmpl", "Info.plist"),
                ("SplaXHostApp.swift.tmpl", "Sources/SplaXHostApp.swift"),
            ] {
                let txt = std::fs::read_to_string(shell_src.join(rel_in))
                    .map_err(|e| format!("Failed reading iOS template '{rel_in}': {e}"))?;
                let rendered = render_template_string(&txt, &vars);
                let dst = out_dir.join(rel_out);
                if let Some(p) = dst.parent() {
                    std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
                }
                std::fs::write(&dst, rendered).map_err(|e| e.to_string())?;
                artifacts.push(dst.display().to_string());
            }
            if let Some(lib_src) = target_tpl_dir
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
                warnings.push("Prebuilt iOS `libsplax_player_mobile.a` requires macOS/Xcode; Xcode SwiftUI Metal wrapper + `Resources/game.splaxpak` scaffolded.".into());
            }
        }
    }

    Ok(serde_json::json!({
        "target": platform.as_str(),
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
            "size_by_extension": pak_report.size_by_extension,
            "size_by_top_dir": pak_report.size_by_top_dir,
        },
        "artifacts": artifacts,
        "warnings": warnings,
    }))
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
