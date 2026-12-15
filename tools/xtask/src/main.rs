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
        /// Optional explicit Rust target triple for desktop templates (e.g. `x86_64-unknown-linux-gnu`)
        #[arg(long)]
        rust_target: Option<String>,
        /// Comma-separated Android ABIs for `android-arm64` (default: `arm64-v8a`; CI emulator: `arm64-v8a,x86_64`)
        #[arg(long, default_value = "arm64-v8a")]
        android_abis: String,
        /// Also build `aarch64-apple-ios-sim` and package `libsplax_player_mobile.xcframework` (macOS only)
        #[arg(long)]
        include_ios_sim: bool,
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

fn find_ndk_root() -> Option<PathBuf> {
    for var in ["ANDROID_NDK_HOME", "NDK_HOME", "ANDROID_NDK_ROOT"] {
        if let Ok(v) = std::env::var(var) {
            let p = PathBuf::from(v);
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    for sdk_var in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Ok(sdk) = std::env::var(sdk_var) {
            let ndk_parent = PathBuf::from(sdk).join("ndk");
            if let Ok(rd) = std::fs::read_dir(&ndk_parent) {
                let mut versions: Vec<PathBuf> = rd
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                versions.sort();
                if let Some(latest) = versions.pop() {
                    return Some(latest);
                }
            }
        }
    }
    None
}

fn find_ndk_libcxx_shared(abi: &str) -> Option<PathBuf> {
    let triple = match abi {
        "arm64-v8a" => "aarch64-linux-android",
        "x86_64" => "x86_64-linux-android",
        "armeabi-v7a" => "arm-linux-androideabi",
        "x86" => "i686-linux-android",
        _ => return None,
    };
    let ndk = find_ndk_root()?;
    let prebuilt = ndk.join("toolchains/llvm/prebuilt");
    let rd = std::fs::read_dir(prebuilt).ok()?;
    for host_ent in rd.flatten() {
        let cand = host_ent
            .path()
            .join("sysroot/usr/lib")
            .join(triple)
            .join("libc++_shared.so");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn build_template(
    target: TemplateTarget,
    profile_opt: Option<&str>,
    out_root: &Path,
    rust_target: Option<&str>,
    android_abis: &str,
    include_ios_sim: bool,
) -> Result<(), String> {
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
            if let Some(rt) = rust_target {
                cmd.args(["--target", rt]);
            }
            run_checked(&mut cmd, &format!("cargo build -p splax-player --profile {profile}"))?;
            let bin = match rust_target {
                Some(rt) => root
                    .join("target")
                    .join(rt)
                    .join(profile_output_dir(profile))
                    .join("splax-player.exe"),
                None => root
                    .join("target")
                    .join(profile_output_dir(profile))
                    .join("splax-player.exe"),
            };
            std::fs::copy(&bin, dest.join("splax-player.exe"))
                .map_err(|e| format!("Failed copying '{}': {e}", bin.display()))?;
        }
        TemplateTarget::LinuxX64 | TemplateTarget::MacosArm64 => {
            let mut cmd = Command::new("cargo");
            cmd.current_dir(&root)
                .args(["build", "-p", "splax-player", "--profile", profile]);
            if let Some(rt) = rust_target {
                cmd.args(["--target", rt]);
            }
            run_checked(&mut cmd, &format!("cargo build -p splax-player --profile {profile}"))?;
            let bin = match rust_target {
                Some(rt) => root
                    .join("target")
                    .join(rt)
                    .join(profile_output_dir(profile))
                    .join("splax-player"),
                None => root
                    .join("target")
                    .join(profile_output_dir(profile))
                    .join("splax-player"),
            };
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
            let abis: Vec<&str> = android_abis
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            let abis = if abis.is_empty() { vec!["arm64-v8a"] } else { abis };
            if Command::new("cargo-ndk").arg("--version").output().is_ok() {
                let jni_dir = dest.join("jniLibs");
                std::fs::create_dir_all(&jni_dir).map_err(|e| e.to_string())?;
                let mut ndk = Command::new("cargo");
                ndk.current_dir(&root).arg("ndk").arg("--link-libcxx-shared");
                for abi in &abis {
                    ndk.args(["-t", abi]);
                }
                ndk.args([
                    "-o",
                    &jni_dir.display().to_string(),
                    "build",
                    "-p",
                    "splax-player-mobile",
                    "--profile",
                    profile,
                ]);
                run_checked(
                    &mut ndk,
                    &format!("cargo ndk --link-libcxx-shared -t {} build -p splax-player-mobile", abis.join(",")),
                )?;
                for abi in &abis {
                    if let Some(libcxx) = find_ndk_libcxx_shared(abi) {
                        let dst = jni_dir.join(abi).join("libc++_shared.so");
                        std::fs::copy(&libcxx, &dst).map_err(|e| {
                            format!("Failed copying '{}' -> '{}': {e}", libcxx.display(), dst.display())
                        })?;
                        println!("[xtask] Bundled NDK libc++_shared.so for {abi}");
                    } else {
                        println!("[xtask] Warn: could not locate NDK libc++_shared.so for {abi}; ensure ANDROID_NDK_HOME is set.");
                    }
                }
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
                let dev_lib = root
                    .join("target/aarch64-apple-ios")
                    .join(profile_output_dir(profile))
                    .join("libsplax_player_mobile.a");
                std::fs::copy(&dev_lib, dest.join("libsplax_player_mobile.a"))
                    .map_err(|e| e.to_string())?;

                if include_ios_sim {
                    let mut sim_cmd = Command::new("cargo");
                    sim_cmd.current_dir(&root).args([
                        "build",
                        "--target",
                        "aarch64-apple-ios-sim",
                        "-p",
                        "splax-player-mobile",
                        "--profile",
                        profile,
                    ]);
                    run_checked(
                        &mut sim_cmd,
                        "cargo build --target aarch64-apple-ios-sim -p splax-player-mobile",
                    )?;
                    let sim_lib = root
                        .join("target/aarch64-apple-ios-sim")
                        .join(profile_output_dir(profile))
                        .join("libsplax_player_mobile.a");
                    let xcfw_out = dest.join("libsplax_player_mobile.xcframework");
                    if xcfw_out.exists() {
                        let _ = std::fs::remove_dir_all(&xcfw_out);
                    }
                    let mut xcb = Command::new("xcodebuild");
                    xcb.args([
                        "-create-xcframework",
                        "-library",
                        &dev_lib.display().to_string(),
                        "-library",
                        &sim_lib.display().to_string(),
                        "-output",
                        &xcfw_out.display().to_string(),
                    ]);
                    run_checked(&mut xcb, "xcodebuild -create-xcframework (ios-arm64 + ios-arm64-sim)")?;
                }
            } else {
                println!("[xtask] Note: iOS staticlib requires macOS/Xcode; staged iOS XcodeGen/Swift shell.");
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
    build_template(host_target, Some(profile), &tpl_dir, None, "arm64-v8a", false)?;
    if !skip_web {
        build_template(TemplateTarget::WebWebgpu, Some("release"), &tpl_dir, None, "arm64-v8a", false)?;
    }
    build_template(TemplateTarget::AndroidArm64, Some(profile), &tpl_dir, None, "arm64-v8a", false)?;
    build_template(TemplateTarget::IosArm64, Some(profile), &tpl_dir, None, "arm64-v8a", false)?;

    // 3b. Stage SplaX Lite / Social Web publishing templates (Xiaohongshu MiniTool, Bilibili MiniGame & H5)
    for social_tpl in ["web_lite", "xhs_minitool", "bilibili_minigame", "bilibili_h5"] {
        let src = root.join("templates").join(social_tpl);
        if src.is_dir() {
            let dst = tpl_dir.join(social_tpl);
            copy_dir_recursive(&src, &dst)?;
            let manifest = write_template_manifest(&dst, social_tpl, profile)?;
            let total_bytes: u64 = manifest.files.values().map(|f| f.bytes).sum();
            println!(
                "[xtask] Staged social template '{}' ({} files, {:.2} KiB) -> {}",
                social_tpl,
                manifest.files.len(),
                (total_bytes as f64) / 1024.0,
                dst.display()
            );
        }
    }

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

fn collect_cpp_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let rd = std::fs::read_dir(dir)
        .map_err(|e| format!("Failed reading Luau source dir '{}': {e}", dir.display()))?;
    for ent in rd {
        let ent = ent.map_err(|e| e.to_string())?;
        let p = ent.path();
        if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("cpp") {
            out.push(p);
        }
    }
    Ok(())
}

fn find_emxx_command() -> Option<&'static str> {
    let candidates: &[&str] = if cfg!(windows) {
        &["em++.bat", "em++"]
    } else {
        &["em++"]
    };
    for &c in candidates {
        if Command::new(c).arg("--version").output().is_ok() {
            return Some(c);
        }
    }
    None
}

fn build_luau_wasm(luau_src: &Path, out_dir: &Path) -> Result<(), String> {
    if !luau_src.is_dir() {
        return Err(format!(
            "Luau source directory '{}' does not exist",
            luau_src.display()
        ));
    }
    let Some(emxx) = find_emxx_command() else {
        return Err(
            "Emscripten (`em++`) was not found in PATH. Install emsdk, activate `emsdk_env`, and retry `cargo xtask build-luau-wasm`."
                .to_string(),
        );
    };
    let root = repo_root();
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("Failed creating '{}': {e}", out_dir.display()))?;

    let mut sources = vec![root.join("native/luau_wasm_sidecar/luau_sidecar.cpp")];
    for sub in ["Ast/src", "Compiler/src", "VM/src"] {
        collect_cpp_files(&luau_src.join(sub), &mut sources)?;
    }
    sources.sort();

    let mut cmd = Command::new(emxx);
    cmd.current_dir(&root)
        .args(["-O3", "-std=c++20", "-fexceptions"]);
    for inc in [
        "Common/include",
        "Ast/include",
        "Compiler/include",
        "VM/include",
    ] {
        cmd.arg(format!("-I{}", luau_src.join(inc).display()));
    }
    for src in &sources {
        cmd.arg(src);
    }
    let out_js = out_dir.join("luau_vm.js");
    cmd.args([
        "-sMODULARIZE=1",
        "-sEXPORT_ES6=1",
        "-sALLOW_MEMORY_GROWTH=1",
        "-sEXPORTED_FUNCTIONS=['_splax_luau_new','_splax_luau_free','_splax_luau_register','_splax_luau_reset','_splax_luau_step_json']",
        "-sEXPORTED_RUNTIME_METHODS=['ccall','cwrap']",
        "-o",
        &out_js.display().to_string(),
    ]);
    run_checked(
        &mut cmd,
        &format!("em++ ({} C++ files) -> {}", sources.len(), out_js.display()),
    )
}

fn main() {
    let cli = Cli::parse();
    let res = match cli.cmd {
        Cmd::BuildTemplate {
            target,
            profile,
            out_dir,
            rust_target,
            android_abis,
            include_ios_sim,
        } => build_template(
            target,
            profile.as_deref(),
            &out_dir,
            rust_target.as_deref(),
            &android_abis,
            include_ios_sim,
        ),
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
