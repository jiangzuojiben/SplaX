//! Full-Engine Asset Dependency Graph, Tree-Shaking Culler, L2 Texture Cooker,
//! Optional Auto-Bake SDF Cooker, and L3 Multi-Pak Chunk Planner.

use engine_assets::asset_server::{AssetByteSource, AssetServer};
use engine_assets::codecs::{AssetExportOptions, AssetFormat, export_splats_to_path};
use engine_core::platform::PlatformKind;
use engine_ecs::components::{CsgGroupComp, SplatAssetRefComp, Transform};
use engine_ecs::world::EntityBlueprint;
use engine_scene::scene_doc::{SceneDoc, assemble_scene_instances, expand_prefab_refs_in_world};
use engine_splat::ProceduralSdfComp;
use engine_splat::types::SplatGpu;
use engine_vfs::{
    ChunkStrategy, ExportPresetsFile, PROJECT_MANIFEST_FILENAME, PackMode, ProjectContext, Vfs,
    glob_matches, normalize_rel_path, sha256_hex,
};
use glam::Mat4;
use image::ImageFormat;
use image::imageops::FilterType;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CulledFileEntry {
    pub path: String,
    pub bytes: u64,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MissingRefIssue {
    pub from_file: String,
    pub ref_uri: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DynamicRefWarning {
    pub file: String,
    pub line: usize,
    pub snippet: String,
    pub suggestion: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnbakedSdfScene {
    pub scene: String,
    pub unbaked_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlannedChunk {
    pub name: String,
    pub entry_scene: String,
    pub preload: bool,
    pub files: Vec<String>,
    pub raw_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackAnalysisReport {
    pub mode: PackMode,
    pub target: String,
    pub total_project_files: usize,
    pub total_project_bytes: u64,
    pub kept_files: Vec<String>,
    pub kept_bytes: u64,
    pub culled_files: Vec<CulledFileEntry>,
    pub culled_bytes: u64,
    pub why_included: BTreeMap<String, Vec<String>>,
    pub missing_refs: Vec<MissingRefIssue>,
    pub dynamic_ref_warnings: Vec<DynamicRefWarning>,
    pub unbaked_sdf_scenes: Vec<UnbakedSdfScene>,
    pub reachable_luau_modules: Vec<String>,
    pub top_kept_files: Vec<(String, u64)>,
    pub base_files: Vec<String>,
    pub chunks: Vec<PlannedChunk>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TextureCookReport {
    pub resized_count: usize,
    pub saved_bytes: u64,
    pub cache_hits: usize,
    pub resized_files: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AutoBakeReport {
    pub baked_scenes: Vec<String>,
    pub baked_entities: usize,
    pub baked_splats: usize,
    pub generated_assets: Vec<String>,
}

fn collect_project_files_with_sizes(
    root: &Path,
) -> Result<BTreeMap<String, u64>, String> {
    let mut out = BTreeMap::new();
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, u64>) -> Result<(), String> {
        let rd = std::fs::read_dir(dir)
            .map_err(|e| format!("Failed scanning '{}': {e}", dir.display()))?;
        for ent in rd {
            let ent = ent.map_err(|e| e.to_string())?;
            let path = ent.path();
            let name = ent.file_name().to_string_lossy().to_string();
            if name.starts_with('.')
                || name.eq_ignore_ascii_case("dist")
                || name.eq_ignore_ascii_case("target")
                || name.ends_with(".splaxpak")
            {
                continue;
            }
            let meta = std::fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                walk(root, &path, out)?;
            } else if meta.is_file() {
                let rel = path
                    .strip_prefix(root)
                    .map_err(|_| "strip_prefix failed".to_string())?
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                out.insert(rel, meta.len());
            }
        }
        Ok(())
    }
    walk(root, root, &mut out)?;
    Ok(out)
}

fn is_editor_only_asset(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    lower.starts_with("scripts/editor/")
        || lower.ends_with(".d.luau")
        || lower == ".luaurc"
        || lower.ends_with(".workflow.json")
        || lower.ends_with(".lightrig.json")
}

fn is_other_platform_plugin(rel: &str, platform: PlatformKind, plugins_dir: &str) -> bool {
    let pdir = plugins_dir.trim_matches('/');
    let prefix = format!("{pdir}/");
    let Some(rest) = rel.strip_prefix(&prefix) else {
        return false;
    };
    // Web and Mobile never load native desktop C-ABI DLL/SO/DYLIB plugins
    if matches!(
        platform,
        PlatformKind::Web | PlatformKind::Android | PlatformKind::Ios
    ) {
        return true;
    }
    let expected_sub = match platform {
        PlatformKind::Windows => "windows-",
        PlatformKind::Linux => "linux-",
        PlatformKind::MacOs => "macos-",
        _ => return true,
    };
    // If organized into `plugins/<os>-<arch>/...`, strip other OS subdirectories
    if let Some(first_seg) = rest.split('/').next() {
        let lower = first_seg.to_ascii_lowercase();
        if (lower.starts_with("windows-")
            || lower.starts_with("linux-")
            || lower.starts_with("macos-"))
            && !lower.starts_with(expected_sub)
        {
            return true;
        }
    }
    false
}

fn resolve_script_module_to_rel(
    raw_mod: &str,
    scripts_dir: &str,
    aliases: &BTreeMap<String, String>,
    all_files: &BTreeMap<String, u64>,
) -> Option<String> {
    let trimmed = raw_mod.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(stripped) = trimmed.strip_prefix("res://") {
        if let Ok(norm) = normalize_rel_path(stripped) {
            if all_files.contains_key(&norm) {
                return Some(norm);
            }
            let with_ext = format!("{norm}.luau");
            if all_files.contains_key(&with_ext) {
                return Some(with_ext);
            }
        }
    }
    let mut expanded = trimmed.replace('\\', "/");
    for (alias, target_dir) in aliases {
        let alias_prefix = format!("{}/", alias.trim_end_matches('/'));
        if let Some(rest) = expanded.strip_prefix(&alias_prefix) {
            expanded = format!("{}/{}", target_dir.trim_matches('/'), rest);
            break;
        }
    }
    if let Some(rest) = expanded.strip_prefix("@game/") {
        expanded = format!("{}/{}", scripts_dir.trim_matches('/'), rest);
    }
    let stem = expanded
        .trim_end_matches(".luau")
        .trim_end_matches(".lua")
        .trim_start_matches("./");
    let candidates = [
        format!("{stem}.luau"),
        format!("{}/{stem}.luau", scripts_dir.trim_matches('/')),
        format!("{stem}/init.luau"),
        format!("{}/{stem}/init.luau", scripts_dir.trim_matches('/')),
    ];
    for cand in candidates {
        if let Ok(norm) = normalize_rel_path(&cand) {
            if all_files.contains_key(&norm) {
                return Some(norm);
            }
        }
    }
    None
}

/// Extract all quoted `"res://..."` or `'res://...'` URIs from any RON/JSON/Luau text file.
fn extract_res_uri_literals(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let q = bytes[i];
        if q == b'"' || q == b'\'' {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != q {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' {
                    break;
                }
                i += 1;
            }
            if i < bytes.len() && bytes[i] == q {
                if let Ok(s) = std::str::from_utf8(&bytes[start..i]) {
                    if let Some(rest) = s.trim().strip_prefix("res://") {
                        if !rest.is_empty() && !rest.ends_with('/') {
                            out.push(format!("res://{rest}"));
                        }
                    }
                }
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    out
}

/// Extract `script_path: "..."` values from RON / JSON scene or prefab files.
fn extract_script_paths_from_text(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        for key in ["script_path:", "\"script_path\":"] {
            if let Some(pos) = line.find(key) {
                let after = &line[pos + key.len()..];
                if let Some(q1) = after.find('"') {
                    let rest = &after[q1 + 1..];
                    if let Some(q2) = rest.find('"') {
                        let val = rest[..q2].trim();
                        if !val.is_empty() {
                            out.push(val.to_string());
                        }
                    }
                }
            }
        }
    }
    out
}

/// Extract static `require("...")` targets and detect dynamic `res://` / `require(...)` patterns in Luau.
fn scan_luau_dependencies(
    rel_file: &str,
    text: &str,
) -> (Vec<String>, Vec<String>, Vec<DynamicRefWarning>) {
    let res_uris = extract_res_uri_literals(text);
    let mut requires = Vec::new();
    let mut dyn_warnings = Vec::new();

    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("--") {
            continue;
        }
        let line_no = idx + 1;
        // Detect dynamic `res://` concatenation (e.g. `"res://scenes/" .. name`)
        if (line.contains("\"res://") || line.contains("'res://")) && line.contains("..") {
            dyn_warnings.push(DynamicRefWarning {
                file: rel_file.to_string(),
                line: line_no,
                snippet: trimmed.chars().take(120).collect(),
                suggestion: "Dynamic `res://` path concatenation detected; add matching pattern to `export_presets.ron::common.force_include_globs`.".into(),
            });
        }

        // Scan `require(...)` calls on this line
        let mut search = line;
        while let Some(pos) = search.find("require(") {
            let after = &search[pos + "require(".len()..];
            let at = after.trim_start();
            if let Some(q) = at.chars().next().filter(|&c| c == '"' || c == '\'') {
                let rest = &at[1..];
                if let Some(end_q) = rest.find(q) {
                    let after_close = rest[end_q + 1..].trim_start();
                    if after_close.starts_with("..") {
                        dyn_warnings.push(DynamicRefWarning {
                            file: rel_file.to_string(),
                            line: line_no,
                            snippet: trimmed.chars().take(120).collect(),
                            suggestion: "Dynamic `require(...)` detected; add target scripts to `force_include_globs`.".into(),
                        });
                    } else {
                        requires.push(rest[..end_q].to_string());
                    }
                }
            } else {
                dyn_warnings.push(DynamicRefWarning {
                    file: rel_file.to_string(),
                    line: line_no,
                    snippet: trimmed.chars().take(120).collect(),
                    suggestion: "Non-literal `require(...)` detected; add dynamically required modules to `force_include_globs`.".into(),
                });
            }
            search = after;
        }
    }

    (res_uris, requires, dyn_warnings)
}

/// Find sibling GStex sidecar files (e.g. `prop.gstex`, `prop_albedo.png`) for a referenced splat asset.
fn find_splat_sidecars(rel: &str, all_files: &BTreeMap<String, u64>) -> Vec<String> {
    let lower = rel.to_ascii_lowercase();
    if !(lower.ends_with(".spxg2")
        || lower.ends_with(".spz")
        || lower.ends_with(".splat")
        || lower.ends_with(".ply"))
    {
        return Vec::new();
    }
    let p = Path::new(rel);
    let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
        return Vec::new();
    };
    let parent = p
        .parent()
        .map(|d| d.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let prefix = if parent.is_empty() {
        format!("{stem}")
    } else {
        format!("{parent}/{stem}")
    };
    let mut out = Vec::new();
    for cand in all_files.keys() {
        if cand == rel {
            continue;
        }
        if cand.starts_with(&format!("{prefix}.gstex"))
            || cand.starts_with(&format!("{prefix}_albedo."))
            || cand.starts_with(&format!("{prefix}_normal."))
            || cand.starts_with(&format!("{prefix}_orm."))
        {
            out.push(cand.clone());
        }
    }
    out
}

fn expand_single_file_deps(
    root: &Path,
    rel: &str,
    ctx: &ProjectContext,
    all_files: &BTreeMap<String, u64>,
    missing_refs: &mut Vec<MissingRefIssue>,
    dynamic_warnings: &mut Vec<DynamicRefWarning>,
    unbaked_sdf_scenes: &mut BTreeMap<String, usize>,
) -> Vec<String> {
    let mut deps = Vec::new();
    let lower = rel.to_ascii_lowercase();

    // Splat GStex sidecar auto-retention
    deps.extend(find_splat_sidecars(rel, all_files));

    let is_text_dep = lower.ends_with(".ron")
        || lower.ends_with(".json")
        || lower.ends_with(".luau")
        || lower.ends_with(".lua")
        || lower.ends_with(".wgsl");
    if !is_text_dep {
        return deps;
    }

    let Ok(text) = std::fs::read_to_string(root.join(rel)) else {
        return deps;
    };

    if lower.ends_with(".luau") || lower.ends_with(".lua") {
        let (res_uris, requires, warns) = scan_luau_dependencies(rel, &text);
        dynamic_warnings.extend(warns);
        for uri in res_uris {
            if let Ok(norm) = normalize_rel_path(&uri) {
                if all_files.contains_key(&norm) {
                    deps.push(norm);
                } else {
                    missing_refs.push(MissingRefIssue {
                        from_file: rel.to_string(),
                        ref_uri: uri,
                    });
                }
            }
        }
        for req in requires {
            if let Some(resolved) = resolve_script_module_to_rel(
                &req,
                &ctx.manifest.paths.scripts,
                &ctx.manifest.scripts.require_aliases,
                all_files,
            ) {
                deps.push(resolved);
            } else {
                missing_refs.push(MissingRefIssue {
                    from_file: rel.to_string(),
                    ref_uri: format!("require({req})"),
                });
            }
        }
        return deps;
    }

    // RON / JSON scenes, prefabs, rgraphs, VFX, sequences
    for uri in extract_res_uri_literals(&text) {
        if let Ok(norm) = normalize_rel_path(&uri) {
            if all_files.contains_key(&norm) {
                deps.push(norm);
            } else {
                // Directory reference (e.g. soundbanks_root): include all files under prefix
                let dir_prefix = format!("{norm}/");
                let under: Vec<String> = all_files
                    .keys()
                    .filter(|k| k.starts_with(&dir_prefix))
                    .cloned()
                    .collect();
                if !under.is_empty() {
                    deps.extend(under);
                } else {
                    missing_refs.push(MissingRefIssue {
                        from_file: rel.to_string(),
                        ref_uri: uri,
                    });
                }
            }
        }
    }

    for spath in extract_script_paths_from_text(&text) {
        if let Some(resolved) = resolve_script_module_to_rel(
            &spath,
            &ctx.manifest.paths.scripts,
            &ctx.manifest.scripts.require_aliases,
            all_files,
        ) {
            deps.push(resolved);
        } else {
            missing_refs.push(MissingRefIssue {
                from_file: rel.to_string(),
                ref_uri: format!("script:{spath}"),
            });
        }
    }

    // Check unbaked ProceduralSdfComp / CsgGroupComp count on scene files
    if lower.ends_with(".ron") && !lower.ends_with(".prefab.ron") && rel != PROJECT_MANIFEST_FILENAME {
        if let Ok(doc) = SceneDoc::load_from_str(&text, "ron", rel) {
            let unbaked = doc
                .entities
                .iter()
                .filter(|bp| {
                    (bp.has_comp("sdf")
                        || bp.has_comp("procedural_sdf")
                        || bp.has_comp("csg_group"))
                        && !(bp.has_comp("splat_asset_ref") || bp.has_comp("splat_asset"))
                })
                .count();
            if unbaked > 0 {
                unbaked_sdf_scenes.insert(rel.to_string(), unbaked);
            }
        }
    }

    deps
}

fn bfs_closure(
    root: &Path,
    seed_roots: &[(String, String)], // (rel_path, root_label)
    ctx: &ProjectContext,
    all_files: &BTreeMap<String, u64>,
    missing_refs: &mut Vec<MissingRefIssue>,
    dynamic_warnings: &mut Vec<DynamicRefWarning>,
    unbaked_sdf_scenes: &mut BTreeMap<String, usize>,
) -> BTreeMap<String, Vec<String>> {
    let mut why: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut queue: VecDeque<String> = VecDeque::new();

    for (rel, label) in seed_roots {
        if all_files.contains_key(rel) && !why.contains_key(rel) {
            why.insert(rel.clone(), vec![label.clone(), rel.clone()]);
            queue.push_back(rel.clone());
        }
    }

    while let Some(cur) = queue.pop_front() {
        let deps = expand_single_file_deps(
            root,
            &cur,
            ctx,
            all_files,
            missing_refs,
            dynamic_warnings,
            unbaked_sdf_scenes,
        );
        let cur_chain = why.get(&cur).cloned().unwrap_or_default();
        for dep in deps {
            if !why.contains_key(&dep) && all_files.contains_key(&dep) {
                let mut chain = cur_chain.clone();
                chain.push(dep.clone());
                why.insert(dep.clone(), chain);
                queue.push_back(dep);
            }
        }
    }
    why
}

fn sanitize_chunk_name(scene_rel: &str) -> String {
    let stem = Path::new(scene_rel)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("chunk");
    let clean: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c.to_ascii_lowercase() } else { '_' })
        .collect();
    if clean.is_empty() { "chunk".to_string() } else { clean }
}

/// Analyze full project dependencies, apply tree-shaking + platform/editor culling,
/// and compute L3 per-scene chunk assignments.
pub fn analyze_project_pack(
    ctx: &ProjectContext,
    presets: &ExportPresetsFile,
    platform: PlatformKind,
    target_label: &str,
    mode_override: Option<PackMode>,
    chunk_override: Option<ChunkStrategy>,
) -> Result<PackAnalysisReport, String> {
    let root = ctx
        .vfs
        .project_root()
        .ok_or_else(|| "Cannot analyze an already-packed .splaxpak; point --project at source directory".to_string())?;

    let all_files = collect_project_files_with_sizes(root)?;
    let total_project_files = all_files.len();
    let total_project_bytes: u64 = all_files.values().copied().sum();
    let mode = mode_override.unwrap_or(presets.common.pack_mode);
    let chunk_strategy = chunk_override.unwrap_or(presets.common.chunk_strategy);

    // Build core root seeds
    let mut core_roots: Vec<(String, String)> = Vec::new();
    if all_files.contains_key(PROJECT_MANIFEST_FILENAME) {
        core_roots.push((PROJECT_MANIFEST_FILENAME.into(), "root:manifest".into()));
    }
    let startup_norm = normalize_rel_path(&ctx.manifest.startup_scene).unwrap_or_default();
    if !startup_norm.is_empty() {
        core_roots.push((startup_norm.clone(), "root:startup_scene".into()));
    }
    if let Some(ref icon) = ctx.manifest.window.icon {
        if let Ok(n) = normalize_rel_path(icon) {
            core_roots.push((n, "root:window_icon".into()));
        }
    }
    for al in &ctx.manifest.scripts.autoloads {
        if let Some(rel) = resolve_script_module_to_rel(
            al,
            &ctx.manifest.paths.scripts,
            &ctx.manifest.scripts.require_aliases,
            &all_files,
        ) {
            core_roots.push((rel, format!("root:autoload({al})")));
        }
    }
    for ch in &ctx.manifest.scripts.cue_handlers {
        if let Some(rel) = resolve_script_module_to_rel(
            ch,
            &ctx.manifest.paths.scripts,
            &ctx.manifest.scripts.require_aliases,
            &all_files,
        ) {
            core_roots.push((rel, format!("root:cue_handler({ch})")));
        }
    }
    if let Some(ref mp) = ctx.manifest.audio.manifest_path {
        if let Ok(n) = normalize_rel_path(mp) {
            core_roots.push((n, "root:audio_manifest".into()));
        }
    }
    if let Ok(sb_dir) = normalize_rel_path(&ctx.manifest.audio.soundbanks_root) {
        let prefix = format!("{sb_dir}/");
        for k in all_files.keys().filter(|k| k.starts_with(&prefix)) {
            core_roots.push((k.clone(), "root:soundbanks".into()));
        }
    }
    // Engine-recognized project gameplay data configs (data-driven skill / elemental profiles)
    if all_files.contains_key("data/element_skills.ron") {
        core_roots.push(("data/element_skills.ron".into(), "root:element_skills".into()));
    }
    // Force-include globs (for dynamically constructed paths)
    for rel in all_files.keys() {
        if presets
            .common
            .force_include_globs
            .iter()
            .any(|g| glob_matches(g, rel))
        {
            core_roots.push((rel.clone(), "root:force_include".into()));
        }
    }

    // Extra entry scenes
    let mut entry_scenes_norm: Vec<String> = Vec::new();
    for s in &presets.common.entry_scenes {
        if let Ok(n) = normalize_rel_path(s) {
            if !n.is_empty() && n != startup_norm && !entry_scenes_norm.contains(&n) {
                entry_scenes_norm.push(n);
            }
        }
    }

    let mut all_roots = core_roots.clone();
    for es in &entry_scenes_norm {
        all_roots.push((es.clone(), format!("root:entry_scene({es})")));
    }

    let mut missing_refs = Vec::new();
    let mut dynamic_warnings = Vec::new();
    let mut unbaked_map = BTreeMap::new();

    let reachable_why = bfs_closure(
        root,
        &all_roots,
        ctx,
        &all_files,
        &mut missing_refs,
        &mut dynamic_warnings,
        &mut unbaked_map,
    );

    // Filter all project files into kept vs culled
    let mut kept_set: BTreeSet<String> = BTreeSet::new();
    let mut culled_files: Vec<CulledFileEntry> = Vec::new();
    let mut why_included: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for (rel, &bytes) in &all_files {
        let is_manifest = rel.eq_ignore_ascii_case(PROJECT_MANIFEST_FILENAME);
        let is_force = presets
            .common
            .force_include_globs
            .iter()
            .any(|g| glob_matches(g, rel));

        if !is_manifest && !is_force {
            if presets.common.strip_editor_assets && is_editor_only_asset(rel) {
                culled_files.push(CulledFileEntry {
                    path: rel.clone(),
                    bytes,
                    reason: "editor_asset".into(),
                });
                continue;
            }
            if is_other_platform_plugin(rel, platform, &ctx.manifest.paths.plugins) {
                culled_files.push(CulledFileEntry {
                    path: rel.clone(),
                    bytes,
                    reason: "other_platform_plugin".into(),
                });
                continue;
            }
            if !presets.common.include_globs.is_empty()
                && !presets
                    .common
                    .include_globs
                    .iter()
                    .any(|g| glob_matches(g, rel))
            {
                culled_files.push(CulledFileEntry {
                    path: rel.clone(),
                    bytes,
                    reason: "not_in_include_globs".into(),
                });
                continue;
            }
            if presets
                .common
                .exclude_globs
                .iter()
                .any(|g| glob_matches(g, rel))
            {
                culled_files.push(CulledFileEntry {
                    path: rel.clone(),
                    bytes,
                    reason: "excluded_glob".into(),
                });
                continue;
            }
            if mode == PackMode::ReachableFromRoots && !reachable_why.contains_key(rel) {
                culled_files.push(CulledFileEntry {
                    path: rel.clone(),
                    bytes,
                    reason: "unreferenced".into(),
                });
                continue;
            }
        }

        kept_set.insert(rel.clone());
        if let Some(chain) = reachable_why.get(rel) {
            why_included.insert(rel.clone(), chain.clone());
        } else {
            why_included.insert(rel.clone(), vec!["mode:all_resources".into(), rel.clone()]);
        }
    }

    // L3 Multi-Pak Chunking (`ChunkStrategy::ByScene`):
    // Shared assets (used by core roots OR by >= 2 entry scenes) are promoted to `base_files`.
    // Exclusive non-startup scene assets go into their per-scene chunk.
    let base_files: Vec<String>;
    let mut chunks: Vec<PlannedChunk> = Vec::new();
    if chunk_strategy == ChunkStrategy::ByScene && !entry_scenes_norm.is_empty() {
        let mut dummy_m = Vec::new();
        let mut dummy_d = Vec::new();
        let mut dummy_u = BTreeMap::new();

        let core_closure: BTreeSet<String> = bfs_closure(
            root,
            &core_roots,
            ctx,
            &all_files,
            &mut dummy_m,
            &mut dummy_d,
            &mut dummy_u,
        )
        .into_keys()
        .collect();

        let mut per_scene_closures: Vec<(String, BTreeSet<String>)> = Vec::new();
        let mut ref_count: BTreeMap<String, usize> = BTreeMap::new();
        for es in &entry_scenes_norm {
            let closure: BTreeSet<String> = bfs_closure(
                root,
                &[(es.clone(), format!("chunk:{es}"))],
                ctx,
                &all_files,
                &mut dummy_m,
                &mut dummy_d,
                &mut dummy_u,
            )
            .into_keys()
            .filter(|f| kept_set.contains(f))
            .collect();
            for f in &closure {
                *ref_count.entry(f.clone()).or_insert(0) += 1;
            }
            per_scene_closures.push((es.clone(), closure));
        }

        let mut assigned_to_chunk: BTreeSet<String> = BTreeSet::new();
        for (es, closure) in per_scene_closures {
            let cname = sanitize_chunk_name(&es);
            let mut exclusive: Vec<String> = closure
                .into_iter()
                .filter(|f| !core_closure.contains(f) && ref_count.get(f).copied().unwrap_or(0) == 1)
                .collect();
            exclusive.sort();
            if exclusive.is_empty() {
                continue;
            }
            let raw_bytes: u64 = exclusive
                .iter()
                .map(|f| all_files.get(f).copied().unwrap_or(0))
                .sum();
            for f in &exclusive {
                assigned_to_chunk.insert(f.clone());
            }
            let preload = presets.common.preload_chunks.iter().any(|p| p == &cname);
            chunks.push(PlannedChunk {
                name: cname,
                entry_scene: format!("res://{es}"),
                preload,
                files: exclusive,
                raw_bytes,
            });
        }

        base_files = kept_set
            .iter()
            .filter(|f| !assigned_to_chunk.contains(*f))
            .cloned()
            .collect();
    } else {
        base_files = kept_set.iter().cloned().collect();
    }

    // Collect reachable Luau module names for AOT transpiler tree-shaking
    let scripts_prefix = format!("{}/", ctx.manifest.paths.scripts.trim_matches('/'));
    let reachable_luau_modules: Vec<String> = kept_set
        .iter()
        .filter(|rel| rel.ends_with(".luau") && !rel.ends_with(".d.luau"))
        .map(|rel| {
            rel.strip_prefix(&scripts_prefix)
                .unwrap_or(rel)
                .trim_end_matches(".luau")
                .to_string()
        })
        .collect();

    let kept_files: Vec<String> = kept_set.into_iter().collect();
    let kept_bytes: u64 = kept_files
        .iter()
        .map(|f| all_files.get(f).copied().unwrap_or(0))
        .sum();
    let culled_bytes: u64 = culled_files.iter().map(|c| c.bytes).sum();

    let mut top_kept_files: Vec<(String, u64)> = kept_files
        .iter()
        .map(|f| (f.clone(), all_files.get(f).copied().unwrap_or(0)))
        .collect();
    top_kept_files.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_kept_files.truncate(20);

    let unbaked_sdf_scenes: Vec<UnbakedSdfScene> = unbaked_map
        .into_iter()
        .map(|(scene, unbaked_count)| UnbakedSdfScene {
            scene,
            unbaked_count,
        })
        .collect();

    Ok(PackAnalysisReport {
        mode,
        target: target_label.to_string(),
        total_project_files,
        total_project_bytes,
        kept_files,
        kept_bytes,
        culled_files,
        culled_bytes,
        why_included,
        missing_refs,
        dynamic_ref_warnings: dynamic_warnings,
        unbaked_sdf_scenes,
        reachable_luau_modules,
        top_kept_files,
        base_files,
        chunks,
    })
}

/// L2 Texture Downscaling Cooker: resizes kept PNG/JPEG textures exceeding `max_dim` into
/// in-memory `cooked_overrides` (backed by content-hashed cache; never mutates source files!).
pub fn cook_platform_textures(
    project_root: &Path,
    kept_files: &[String],
    max_dim: u32,
    cache_dir: Option<&Path>,
    cooked_overrides: &mut BTreeMap<String, Vec<u8>>,
) -> TextureCookReport {
    let mut rep = TextureCookReport::default();
    if max_dim == 0 {
        return rep;
    }
    let tex_cache = cache_dir.map(|d| d.join("textures"));
    if let Some(ref td) = tex_cache {
        let _ = std::fs::create_dir_all(td);
    }

    for rel in kept_files {
        let lower = rel.to_ascii_lowercase();
        let out_fmt = if lower.ends_with(".png") {
            ImageFormat::Png
        } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
            ImageFormat::Jpeg
        } else {
            continue;
        };
        let full = project_root.join(rel);
        let Ok((w, h)) = image::image_dimensions(&full) else {
            continue;
        };
        if w <= max_dim && h <= max_dim {
            continue;
        }
        let Ok(orig_bytes) = std::fs::read(&full) else {
            continue;
        };
        let src_sha = sha256_hex(&orig_bytes);
        let ext = if out_fmt == ImageFormat::Png { "png" } else { "jpg" };
        let cache_path = tex_cache
            .as_ref()
            .map(|td| td.join(format!("{src_sha}_max{max_dim}.{ext}")));

        let cooked_bytes = if let Some(cached) = cache_path.as_ref().and_then(|p| std::fs::read(p).ok()) {
            rep.cache_hits += 1;
            cached
        } else {
            let Ok(img) = image::load_from_memory(&orig_bytes) else {
                continue;
            };
            let resized = img.resize(max_dim, max_dim, FilterType::Triangle);
            let mut cursor = Cursor::new(Vec::new());
            if resized.write_to(&mut cursor, out_fmt).is_err() {
                continue;
            }
            let out = cursor.into_inner();
            if let Some(ref cp) = cache_path {
                let _ = std::fs::write(cp, &out);
            }
            out
        };

        if cooked_bytes.len() < orig_bytes.len() {
            rep.saved_bytes = rep
                .saved_bytes
                .saturating_add((orig_bytes.len() - cooked_bytes.len()) as u64);
        }
        rep.resized_count += 1;
        rep.resized_files.push(format!("{rel} ({w}x{h} -> <={max_dim})"));
        cooked_overrides.insert(rel.clone(), cooked_bytes);
    }
    rep
}

struct PackVfsByteSource(Arc<dyn Vfs>);

impl AssetByteSource for PackVfsByteSource {
    fn read_bytes(&self, uri: &str) -> Result<Vec<u8>, String> {
        self.0.read_res_bytes(uri)
    }

    fn exists(&self, uri: &str) -> bool {
        self.0.exists_res(uri)
    }
}

/// Optional Auto-Bake Heavy SDFs during packaging (`--auto-bake-splats`):
/// Bakes unbaked `ProceduralSdfComp` / `CsgGroupComp` entities in reachable scenes into
/// compressed `.spz` assets injected purely into `cooked_overrides` + `extra_files` (zero disk mutation).
pub fn cook_auto_bake_heavy_sdfs(
    ctx: &ProjectContext,
    unbaked_scenes: &[UnbakedSdfScene],
    threshold: usize,
    cooked_overrides: &mut BTreeMap<String, Vec<u8>>,
    extra_files: &mut Vec<String>,
) -> Result<AutoBakeReport, String> {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut rep = AutoBakeReport::default();

    for entry in unbaked_scenes {
        if entry.unbaked_count < threshold {
            continue;
        }
        let doc = SceneDoc::load_from_vfs(ctx.vfs.as_ref(), &entry.scene)?;
        let mut world = doc.to_world();
        let mut assets = AssetServer::new();
        let _ = expand_prefab_refs_in_world(&mut world, ctx.vfs.as_ref());
        assets.set_base_dir(ctx.vfs.project_root().map(|p| p.to_path_buf()));
        assets.set_byte_source(Some(Arc::new(PackVfsByteSource(Arc::clone(&ctx.vfs)))));

        let assembled = assemble_scene_instances(&world, &mut assets, None);
        let mut inst_splats: BTreeMap<u32, Vec<SplatGpu>> = BTreeMap::new();
        for (sp, &iid) in assembled
            .local_splats
            .iter()
            .zip(assembled.splat_instance_ids.iter())
        {
            inst_splats.entry(iid).or_default().push(*sp);
        }

        let mut baked_world_splats: Vec<SplatGpu> = Vec::new();
        let mut baked_eids = std::collections::HashSet::new();
        for &eid in world.entity_ids() {
            let Some(he) = world.hecs_entity(eid) else {
                continue;
            };
            let is_sdf = world.ecs.get::<&ProceduralSdfComp>(he).is_ok()
                || world.ecs.get::<&CsgGroupComp>(he).is_ok();
            if !is_sdf || world.ecs.get::<&SplatAssetRefComp>(he).is_ok() {
                continue;
            }
            let Some(&inst_idx) = assembled.entity_to_instance.get(&eid) else {
                continue;
            };
            if let Some(splats) = inst_splats.get(&inst_idx) {
                if !splats.is_empty() {
                    let model = Mat4::from_cols_array_2d(&assembled.instances[inst_idx as usize].model);
                    for s in splats {
                        baked_world_splats.push(s.transformed(model));
                    }
                    baked_eids.insert(eid);
                }
            }
        }
        if baked_world_splats.is_empty() {
            continue;
        }

        let slug = sanitize_chunk_name(&entry.scene);
        let spz_rel = format!("assets/__cooked_splats/{slug}_baked.spz");
        let tmp_spz = std::env::temp_dir().join(format!(
            "splax_autobake_{}_{}.spz",
            std::process::id(),
            slug
        ));
        let export_opts = AssetExportOptions {
            format: AssetFormat::Spz,
            ..Default::default()
        };
        export_splats_to_path(&tmp_spz, &baked_world_splats, &export_opts)?;
        let spz_bytes = std::fs::read(&tmp_spz)
            .map_err(|e| format!("Failed reading baked spz '{}': {e}", tmp_spz.display()))?;
        let _ = std::fs::remove_file(&tmp_spz);

        // Rewrite in-memory SceneDoc replacing baked SDF entities with one SplatAssetRefComp
        let mut new_doc = doc.clone();
        new_doc
            .entities
            .retain(|bp| !bp.id.map(|id| baked_eids.contains(&id)).unwrap_or(false));
        let next_id = new_doc
            .entities
            .iter()
            .filter_map(|e| e.id.map(|id| id.0))
            .max()
            .unwrap_or(0)
            + 1;
        let baked_bp = EntityBlueprint {
            id: Some(engine_ecs::components::EntityId(next_id)),
            name: format!("{slug}_AutoBakedSplats"),
            transform: Transform::default(),
            ..Default::default()
        }
        .with_comp(
            "splat_asset_ref",
            &SplatAssetRefComp {
                source_uri: Some(format!("res://{spz_rel}")),
                ..Default::default()
            },
        );
        new_doc.entities.push(baked_bp);

        let rewritten_ron = ron::to_string(&new_doc)
            .map_err(|e| format!("Failed serializing auto-baked scene '{}': {e}", entry.scene))?;
        cooked_overrides.insert(entry.scene.clone(), rewritten_ron.into_bytes());
        cooked_overrides.insert(spz_rel.clone(), spz_bytes);
        extra_files.push(spz_rel.clone());

        rep.baked_scenes.push(entry.scene.clone());
        rep.baked_entities += baked_eids.len();
        rep.baked_splats += baked_world_splats.len();
        rep.generated_assets.push(spz_rel);
    }

    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_vfs::ProjectManifest;

    #[test]
    fn dependency_graph_tree_shakes_unreferenced_assets_and_plans_l3_chunks() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_pack_graph_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        for d in [
            "scenes",
            "prefabs",
            "assets",
            "scripts/autoloads",
            "scripts/behaviors",
            "scripts/editor",
            "plugins/windows-x86_64",
            "plugins/linux-x86_64",
        ] {
            std::fs::create_dir_all(tmp.join(d)).unwrap();
        }

        let mut manifest = ProjectManifest::default();
        manifest.startup_scene = "res://scenes/main.ron".into();
        manifest.scripts.autoloads = vec!["autoloads/boot".into()];
        manifest
            .save_ron(&tmp.join(PROJECT_MANIFEST_FILENAME))
            .unwrap();

        // Startup scene references shared.spz, hero.prefab.ron, and behaviors/hero
        std::fs::write(
            tmp.join("scenes/main.ron"),
            r#"(entities: [
                (name: "Hero", components: {
                    "prefab_ref": (source_uri: "res://prefabs/hero.prefab.ron"),
                    "script": (script_path: "behaviors/hero"),
                })
            ])"#,
        )
        .unwrap();
        std::fs::write(
            tmp.join("prefabs/hero.prefab.ron"),
            r#"(source_uri: "res://assets/shared.spz")"#,
        )
        .unwrap();
        // Level 2 entry scene references shared.spz (promoted to base!) AND level2_boss.spz (exclusive chunk!)
        std::fs::write(
            tmp.join("scenes/level2.ron"),
            r#"(entities: [
                (name: "Shared", components: { "splat_asset_ref": (source_uri: "res://assets/shared.spz") }),
                (name: "Boss", components: { "splat_asset_ref": (source_uri: "res://assets/level2_boss.spz") }),
            ])"#,
        )
        .unwrap();

        // Scripts: autoload requires util; hero has a dynamic res:// path warning; editor script must be culled
        std::fs::write(
            tmp.join("scripts/autoloads/boot.luau"),
            r#"local U = require("@game/behaviors/util"); return {}"#,
        )
        .unwrap();
        std::fs::write(tmp.join("scripts/behaviors/util.luau"), "return {}").unwrap();
        std::fs::write(
            tmp.join("scripts/behaviors/hero.luau"),
            r#"local p = "res://assets/dyn_" .. tostring(1); return {}"#,
        )
        .unwrap();
        std::fs::write(tmp.join("scripts/behaviors/unused_script.luau"), "return {}").unwrap();
        std::fs::write(tmp.join("scripts/editor/inspector_hook.luau"), "return {}").unwrap();

        // Assets: shared, level2 exclusive, orphan unused, and force-included dynamic asset
        std::fs::write(tmp.join("assets/shared.spz"), vec![1u8; 64]).unwrap();
        std::fs::write(tmp.join("assets/level2_boss.spz"), vec![2u8; 128]).unwrap();
        std::fs::write(tmp.join("assets/orphan_unused.spz"), vec![3u8; 4096]).unwrap();
        std::fs::write(tmp.join("assets/dyn_1.png"), vec![4u8; 32]).unwrap();
        std::fs::write(tmp.join("plugins/windows-x86_64/mod.dll"), b"win").unwrap();
        std::fs::write(tmp.join("plugins/linux-x86_64/libmod.so"), b"lin").unwrap();

        let ctx = ProjectContext::open_dir(&tmp).unwrap();
        let mut presets = ExportPresetsFile::default();
        presets.common.entry_scenes = vec!["res://scenes/level2.ron".into()];
        presets.common.force_include_globs = vec!["assets/dyn_*.png".into()];
        presets.common.chunk_strategy = ChunkStrategy::ByScene;

        let report = analyze_project_pack(
            &ctx,
            &presets,
            PlatformKind::Windows,
            "windows",
            Some(PackMode::ReachableFromRoots),
            Some(ChunkStrategy::ByScene),
        )
        .unwrap();

        // Reachable & whitelisted kept
        assert!(report.kept_files.contains(&"scenes/main.ron".to_string()));
        assert!(report.kept_files.contains(&"prefabs/hero.prefab.ron".to_string()));
        assert!(report.kept_files.contains(&"assets/shared.spz".to_string()));
        assert!(report.kept_files.contains(&"assets/level2_boss.spz".to_string()));
        assert!(report.kept_files.contains(&"scripts/behaviors/util.luau".to_string()));
        assert!(report.kept_files.contains(&"assets/dyn_1.png".to_string()));

        // Orphan, unused script, editor script, and Linux plugin culled!
        assert!(!report.kept_files.contains(&"assets/orphan_unused.spz".to_string()));
        assert!(!report.kept_files.contains(&"scripts/behaviors/unused_script.luau".to_string()));
        assert!(!report.kept_files.contains(&"scripts/editor/inspector_hook.luau".to_string()));
        assert!(!report.kept_files.contains(&"plugins/linux-x86_64/libmod.so".to_string()));
        assert!(report.culled_bytes >= 4096);

        // Dynamic path warning emitted
        assert!(!report.dynamic_ref_warnings.is_empty());

        // L3 Chunking: shared.spz promoted to base; level2_boss.spz isolated in chunk `level2`!
        assert!(report.base_files.contains(&"assets/shared.spz".to_string()));
        assert!(!report.base_files.contains(&"assets/level2_boss.spz".to_string()));
        assert_eq!(report.chunks.len(), 1);
        assert_eq!(report.chunks[0].name, "level2");
        assert!(report.chunks[0].files.contains(&"assets/level2_boss.spz".to_string()));
        assert!(!report.chunks[0].files.contains(&"assets/shared.spz".to_string()));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
