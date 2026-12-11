//! `cargo xtask` — SplaX Engine Build & Export Templates SDK Orchestrator.
//!
//! Commands:
//! - `cargo xtask build-template --target <windows-x64|linux-x64|macos-arm64|web-webgpu|android-arm64|ios-arm64>`
//! - `cargo xtask dist-engine [--out dist/engine]`
//! - `cargo xtask verify-templates [--dir dist/templates]`

use clap::{Parser, Subcommand, ValueEnum};
use engine_script::generate_luau_type_stubs;
use engine_vfs::{ENGINE_VERSION_STR, sha256_hex};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Copy, Clone, Debug, ValueEnum)]
enum TemplateTarget {
    #[value(name = "windows-x64")]
    WindowsX64,
    #[value(name = "linux-x64")]
    LinuxX64,
    #[value(name = "macos-arm64")]
    MacosArm64,
    #[value(name = "web-webgpu")]
    WebWebgpu,
    #[value(name = "android-arm64")]
    AndroidArm64,
    #[value(name = "ios-arm64")]
    IosArm64,
}

impl TemplateTarget {
    fn dir_name(self) -> &'static str {
        match self {
            Self::WindowsX64 => "windows-x86_64",
            Self::LinuxX64 => "linux-x86_64",
            Self::MacosArm64 => "macos-aarch64",
            Self::WebWebgpu => "web-wasm-webgpu",
            Self::AndroidArm64 => "android-arm64-v8a",
            Self::IosArm64 => "ios-arm64",
        }
    }
}

#[derive(Parser)]
#[command(name = "xtask", about = "SplaX Engine Build & Export Templates Orchestrator")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compile and stage a prebuilt Export Template for `splax build`
    BuildTemplate {
        #[arg(long, value_enum)]
        target: TemplateTarget,
        /// Cargo profile (`release`, `shipping`, `wasm-shipping`)
        #[arg(long)]
        profile: Option<String>,
        /// Output templates root directory
        #[arg(long, default_value = "dist/templates")]
        out_dir: PathBuf,
    },
    /// Assemble a complete redistributable SplaX Engine SDK (`bin/`, `sdk/`, `templates/`)
    DistEngine {
        /// Version tag (defaults to workspace package version)
        #[arg(long, default_value = ENGINE_VERSION_STR)]
        version: String,
        /// Cargo profile for `splax` / `splax-studio` / `splax-player`
        #[arg(long, default_value = "release")]
        profile: String,
        /// Output directory
        #[arg(long, default_value = "dist/engine")]
        out_dir: PathBuf,
        /// Skip building WebGPU template (faster desktop-only dist)
        #[arg(long)]
        skip_web: bool,
    },
    /// Verify SHA-256 checksums of all staged Export Templates
    VerifyTemplates {
        #[arg(long, default_value = "dist/templates")]
        dir: PathBuf,
    },
    /// Compile the official C++20 Luau WASM sidecar (`luau_vm.js` + `luau_vm.wasm`) via Emscripten
    BuildLuauWasm {
        /// Path to cloned Roblox `luau` source repository
        #[arg(long)]
        luau_src: PathBuf,
        /// Destination web template directory (default: `templates/web_shell`)
        #[arg(long, default_value = "templates/web_shell")]
        out_dir: PathBuf,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct TemplateManifest {
    engine_version: String,
    target: String,
    profile: String,
    files: BTreeMap<String, TemplateFileDigest>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct TemplateFileDigest {
    bytes: u64,
    sha256: String,
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("repo root")
        .to_path_buf()
}

fn run_checked(cmd: &mut Command, label: &str) -> Result<(), String> {
    println!("[xtask] >> {label}");
    let status = cmd
        .status()
        .map_err(|e| format!("Failed to spawn '{label}': {e}"))?;
    if !status.success() {
        return Err(format!("Command '{label}' failed with status {status}"));
    }
    Ok(())
}

fn profile_output_dir(profile: &str) -> &str {
    match profile {
        "dev" | "debug" => "debug",
        other => other,
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst)
        .map_err(|e| format!("Failed creating '{}': {e}", dst.display()))?;
    for entry in std::fs::read_dir(src)
        .map_err(|e| format!("Failed reading '{}': {e}", src.display()))?
    {
        let entry = entry.map_err(|e| e.to_string())?;
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir_recursive(&p, &target)?;
        } else if p.is_file() {
            std::fs::copy(&p, &target)
                .map_err(|e| format!("Failed copying '{}' -> '{}': {e}", p.display(), target.display()))?;
        }
    }
    Ok(())
}

fn write_template_manifest(dir: &Path, target: &str, profile: &str) -> Result<TemplateManifest, String> {
    let mut files = BTreeMap::new();
    fn walk(root: &Path, cur: &Path, out: &mut BTreeMap<String, TemplateFileDigest>) -> Result<(), String> {
        for ent in std::fs::read_dir(cur).map_err(|e| e.to_string())? {
            let ent = ent.map_err(|e| e.to_string())?;
            let p = ent.path();
            if p.file_name().and_then(|s| s.to_str()) == Some("template.manifest.json") {
                continue;
            }
            if p.is_dir() {
                walk(root, &p, out)?;
            } else if p.is_file() {
                let rel = p
                    .strip_prefix(root)
                    .unwrap()
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                let bytes = std::fs::read(&p).map_err(|e| e.to_string())?;
                out.insert(
                    rel,
                    TemplateFileDigest {
                        bytes: bytes.len() as u64,
                        sha256: sha256_hex(&bytes),
                    },
                );
            }
        }
        Ok(())
    }
    walk(dir, dir, &mut files)?;
    let manifest = TemplateManifest {
        engine_version: ENGINE_VERSION_STR.to_string(),
        target: target.to_string(),
        profile: profile.to_string(),
        files,
    };
    let json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("template.manifest.json"), json).map_err(|e| e.to_string())?;
    Ok(manifest)
}

fn build_template(target: TemplateTarget, profile_opt: Option<&str>, out_root: &Path) -> Result<(), String> {
    let root = repo_root();
    let dest = out_root.join(target.dir_name());
    std::fs::create_dir_all(&dest).map_err(|e| format!("Failed creating '{}': {e}", dest.display()))?;

    let profile = profile_opt.unwrap_or(match target {
        TemplateTarget::WebWebgpu => "wasm-shipping",
        _ => "release",
    });

    match target {
        TemplateTarget::WindowsX64 => {
            let mut cmd = Command::new("cargo");
            cmd.current_dir(&root)
                .args(["build", "-p", "splax-player", "--profile", profile]);
            run_checked(&mut cmd, &format!("cargo build -p splax-player --profile {profile}"))?;
            let bin = root
                .join("target")
                .join(profile_output_dir(profile))
                .join("splax-player.exe");
            std::fs::copy(&bin, dest.join("splax-player.exe"))
                .map_err(|e| format!("Failed copying '{}': {e}", bin.display()))?;
        }
        TemplateTarget::LinuxX64 | TemplateTarget::MacosArm64 => {
            let mut cmd = Command::new("cargo");
            cmd.current_dir(&root)
                .args(["build", "-p", "splax-player", "--profile", profile]);
            run_checked(&mut cmd, &format!("cargo build -p splax-player --profile {profile}"))?;
            let bin = root
                .join("target")
                .join(profile_output_dir(profile))
                .join("splax-player");
            std::fs::copy(&bin, dest.join("splax-player"))
                .map_err(|e| format!("Failed copying '{}': {e}", bin.display()))?;
        }
        TemplateTarget::WebWebgpu => {
            let mut cmd = Command::new("cargo");
            cmd.current_dir(&root).args([
                "build",
                "--target",
                "wasm32-unknown-unknown",
                "-p",
                "splax-player-web",
                "--profile",
                profile,
            ]);
            run_checked(
                &mut cmd,
                &format!("cargo build --target wasm32-unknown-unknown -p splax-player-web --profile {profile}"),
            )?;
            let wasm_in = root
                .join("target")
                .join("wasm32-unknown-unknown")
                .join(profile_output_dir(profile))
                .join("splax_player_web.wasm");
            let mut wb = Command::new("wasm-bindgen");
            wb.args([
                "--target",
                "web",
                "--no-typescript",
                "--out-dir",
                &dest.display().to_string(),
                &wasm_in.display().to_string(),
            ]);
            run_checked(&mut wb, "wasm-bindgen --target web splax_player_web.wasm")?;

            // Optional wasm-opt size pass if Binaryen is installed
            let bg_wasm = dest.join("splax_player_web_bg.wasm");
            if Command::new("wasm-opt").arg("--version").output().is_ok() {
                let mut opt = Command::new("wasm-opt");
                opt.args([
                    "-Oz",
                    "--enable-bulk-memory",
                    "--enable-nontrapping-float-to-int",
                    "--enable-sign-ext",
                    "-o",
                    &bg_wasm.display().to_string(),
                    &bg_wasm.display().to_string(),
                ]);
                run_checked(&mut opt, "wasm-opt -Oz splax_player_web_bg.wasm")?;
            } else {
                println!("[xtask] Note: `wasm-opt` not found in PATH; skipping optional Binaryen size pass.");
            }

            // Copy web_shell assets (`index.html.tmpl`, `boot.js`, `luau_bridge.js`, optional `luau_vm.wasm`)
            copy_dir_recursive(&root.join("templates/web_shell"), &dest)?;
        }
        TemplateTarget::AndroidArm64 => {
            copy_dir_recursive(&root.join("templates/mobile/android"), &dest.join("gradle_shell"))?;
            if Command::new("cargo-ndk").arg("--version").output().is_ok() {
                let jni_dir = dest.join("jniLibs");
                std::fs::create_dir_all(&jni_dir).map_err(|e| e.to_string())?;
                let mut ndk = Command::new("cargo");
                ndk.current_dir(&root).args([
                    "ndk",
                    "-t",
                    "arm64-v8a",
                    "-o",
                    &jni_dir.display().to_string(),
                    "build",
                    "-p",
                    "splax-player-mobile",
                    "--profile",
                    profile,
                ]);
                run_checked(&mut ndk, "cargo ndk -t arm64-v8a build -p splax-player-mobile")?;
            } else {
                println!("[xtask] Note: `cargo-ndk` not installed; staged Android Gradle shell only.");
            }
        }
        TemplateTarget::IosArm64 => {
            copy_dir_recursive(&root.join("templates/mobile/ios"), &dest.join("xcode_shell"))?;
            if cfg!(target_os = "macos") {
                let mut cmd = Command::new("cargo");
                cmd.current_dir(&root).args([
                    "build",
                    "--target",
                    "aarch64-apple-ios",
                    "-p",
                    "splax-player-mobile",
                    "--profile",
                    profile,
                ]);
                run_checked(&mut cmd, "cargo build --target aarch64-apple-ios -p splax-player-mobile")?;
                let lib = root
                    .join("target/aarch64-apple-ios")
                    .join(profile_output_dir(profile))
                    .join("libsplax_player_mobile.a");
                std::fs::copy(&lib, dest.join("libsplax_player_mobile.a"))
                    .map_err(|e| e.to_string())?;
            } else {
                println!("[xtask] Note: iOS staticlib requires macOS/Xcode; staged iOS Xcode SwiftUI shell.");
            }
        }
    }

    let manifest = write_template_manifest(&dest, target.dir_name(), profile)?;
    let total_bytes: u64 = manifest.files.values().map(|f| f.bytes).sum();
    println!(
        "[xtask] Staged template '{}' ({} files, {:.2} MiB) -> {}",
        target.dir_name(),
        manifest.files.len(),
        (total_bytes as f64) / (1024.0 * 1024.0),
        dest.display()
    );
    Ok(())
}

fn dist_engine(version: &str, profile: &str, out_dir: &Path, skip_web: bool) -> Result<(), String> {
    let root = repo_root();
    let bundle = out_dir.join(format!("splax-{version}"));
    let bin_dir = bundle.join("bin");
    let sdk_dir = bundle.join("sdk");
    let tpl_dir = bundle.join("templates");
    std::fs::create_dir_all(&bin_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&sdk_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&tpl_dir).map_err(|e| e.to_string())?;

    // 1. Build host engine binaries (`splax`, `splax-player`, `splax-studio`, `splax-harness`)
    let mut cmd = Command::new("cargo");
    cmd.current_dir(&root).args([
        "build",
        "-p",
        "splax",
        "-p",
        "splax-player",
        "-p",
        "splax-studio",
        "-p",
        "splax-harness",
        "--profile",
        profile,
    ]);
    run_checked(
        &mut cmd,
        &format!("cargo build -p splax -p splax-player -p splax-studio -p splax-harness --profile {profile}"),
    )?;

    let target_bin = root.join("target").join(profile_output_dir(profile));
    let exe_ext = if cfg!(windows) { ".exe" } else { "" };
    for name in ["splax", "splax-player", "splax-studio", "splax-harness"] {
        let src = target_bin.join(format!("{name}{exe_ext}"));
        if src.is_file() {
            std::fs::copy(&src, bin_dir.join(format!("{name}{exe_ext}")))
                .map_err(|e| format!("Failed copying '{}': {e}", src.display()))?;
        }
    }

    // 2. Stage SDK type definitions & C-ABI headers
    std::fs::write(sdk_dir.join("splax.d.luau"), generate_luau_type_stubs())
        .map_err(|e| e.to_string())?;
    if root.join("native").is_dir() {
        copy_dir_recursive(&root.join("native"), &sdk_dir.join("native"))?;
    }

    // 3. Stage host desktop template + optional WebGPU + mobile shells
    let host_target = if cfg!(target_os = "windows") {
        TemplateTarget::WindowsX64
    } else if cfg!(target_os = "macos") {
        TemplateTarget::MacosArm64
    } else {
        TemplateTarget::LinuxX64
    };
    build_template(host_target, Some(profile), &tpl_dir)?;
    if !skip_web {
        build_template(TemplateTarget::WebWebgpu, Some("release"), &tpl_dir)?;
    }
    build_template(TemplateTarget::AndroidArm64, Some(profile), &tpl_dir)?;
    build_template(TemplateTarget::IosArm64, Some(profile), &tpl_dir)?;

    let sdk_manifest = serde_json::json!({
        "engine": "SplaX",
        "version": version,
        "profile": profile,
        "host_os": std::env::consts::OS,
        "host_arch": std::env::consts::ARCH,
    });
    std::fs::write(
        bundle.join("engine.manifest.json"),
        serde_json::to_string_pretty(&sdk_manifest).unwrap(),
    )
    .map_err(|e| e.to_string())?;

    println!("[xtask] Engine SDK bundle assembled -> {}", bundle.display());
    Ok(())
}

fn verify_templates(dir: &Path) -> Result<(), String> {
    if !dir.is_dir() {
        return Err(format!("Templates directory '{}' does not exist", dir.display()));
    }
    let mut verified = 0usize;
    for ent in std::fs::read_dir(dir).map_err(|e| e.to_string())? {
        let ent = ent.map_err(|e| e.to_string())?;
        let tdir = ent.path();
        if !tdir.is_dir() {
            continue;
        }
        let mpath = tdir.join("template.manifest.json");
        if !mpath.is_file() {
            continue;
        }
        let txt = std::fs::read_to_string(&mpath).map_err(|e| e.to_string())?;
        let manifest: TemplateManifest = serde_json::from_str(&txt).map_err(|e| e.to_string())?;
        for (rel, digest) in &manifest.files {
            let fpath = tdir.join(rel);
            let bytes = std::fs::read(&fpath)
                .map_err(|e| format!("Missing template file '{}': {e}", fpath.display()))?;
            let actual = sha256_hex(&bytes);
            if actual != digest.sha256 {
                return Err(format!(
                    "SHA-256 mismatch in '{}': expected {}, got {actual}",
                    fpath.display(),
                    digest.sha256
                ));
            }
        }
        println!(
            "[xtask] OK {} (v{}, {} files verified)",
            manifest.target,
            manifest.engine_version,
            manifest.files.len()
        );
        verified += 1;
    }
    println!(
        "[xtask] Verified {verified} export template(s) under '{}'.",
        dir.display()
    );
    Ok(())
}

fn build_luau_wasm(luau_src: &Path, out_dir: &Path) -> Result<(), String> {
    if !luau_src.is_dir() {
        return Err(format!(
            "Luau source directory '{}' does not exist",
            luau_src.display()
        ));
    }
    if Command::new("em++").arg("--version").output().is_err() {
        return Err(
            "Emscripten (`em++`) was not found in PATH. Install emsdk, activate `emsdk_env`, and retry `cargo xtask build-luau-wasm`."
                .to_string(),
        );
    }
    let root = repo_root();
    let script = root.join("native/luau_wasm_sidecar/build_luau_wasm.ps1");
    let mut cmd = Command::new(if cfg!(windows) { "pwsh" } else { "pwsh" });
    cmd.current_dir(&root).args([
        "-File",
        &script.display().to_string(),
        "-LuauSrcDir",
        &luau_src.display().to_string(),
        "-OutDir",
        &out_dir.display().to_string(),
    ]);
    run_checked(&mut cmd, "build_luau_wasm.ps1")
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::BuildTemplate {
            target,
            profile,
            out_dir,
        } => build_template(target, profile.as_deref(), &out_dir),
        Cmd::DistEngine {
            version,
            profile,
            out_dir,
            skip_web,
        } => dist_engine(&version, &profile, &out_dir, skip_web),
        Cmd::VerifyTemplates { dir } => verify_templates(&dir),
        Cmd::BuildLuauWasm { luau_src, out_dir } => build_luau_wasm(&luau_src, &out_dir),
    };
    if let Err(err) = res {
        eprintln!("[xtask] ERROR: {err}");
        std::process::exit(1);
    }
}
