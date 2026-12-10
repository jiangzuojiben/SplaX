//! 3-Tier Procedural & Diagnostic Long-Term Memory (SceneCraft / ShapeLib / ParticleGen).
//! Stores reusable verified entity recipes under `.splax/memory/recipes/*.recipe.json`
//! and accumulated diagnostic lessons in `.splax/memory/lessons.jsonl`.

use engine_ecs::world::EntityBlueprint;
use engine_scene::layout_solver::SpatialConstraint;
use engine_scene::verifier::VerifyCheckKind;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ModelingRecipe {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub summary: String,
    #[serde(default)]
    pub entities: Vec<EntityBlueprint>,
    #[serde(default)]
    pub constraints: Vec<SpatialConstraint>,
    pub verified_score: f32,
    #[serde(default)]
    pub created_at_secs: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct DiagnosticLesson {
    pub id: String,
    pub symptom: String,
    #[serde(default)]
    pub check_kind: Option<VerifyCheckKind>,
    pub root_cause: String,
    pub fix_strategy: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct MemorySearchResult {
    pub query: String,
    pub recipes: Vec<ModelingRecipe>,
    pub lessons: Vec<DiagnosticLesson>,
}

pub fn recipes_dir(workspace_root: &Path) -> PathBuf {
    workspace_root.join(".splax").join("memory").join("recipes")
}

pub fn lessons_file(workspace_root: &Path) -> PathBuf {
    workspace_root.join(".splax").join("memory").join("lessons.jsonl")
}

/// Built-in high-value SplaX modeling lessons derived from `arXiv:2611.01860v1` failure modes.
pub fn builtin_seed_lessons() -> Vec<DiagnosticLesson> {
    vec![
        DiagnosticLesson {
            id: "seed_floating_prop".into(),
            symptom: "Entity fails Support check with vertical gap above floor or pedestal".into(),
            check_kind: Some(VerifyCheckKind::Support),
            root_cause: "Manual Y placement did not account for local splat AABB bottom offset".into(),
            fix_strategy: "Run `splax layout solve` with `GroundSnap` or `OnTopOf` instead of hand-guessing Y coordinates".into(),
            tags: vec!["support".into(), "floating".into(), "layout".into()],
        },
        DiagnosticLesson {
            id: "seed_detached_cap_or_roof".into(),
            symptom: "Child component (cap/roof/canopy/trim) floats detached from parent body (Connectivity error)".into(),
            check_kind: Some(VerifyCheckKind::Connectivity),
            root_cause: "Child Transform offset exceeded parent top socket height".into(),
            fix_strategy: "Use `SnapSocket` (`top` -> `bottom`) or `OnTopOf` against parent entity, then re-verify with `inspect entity-sheet`".into(),
            tags: vec!["connectivity".into(), "arch".into(), "socket".into(), "roof".into()],
        },
        DiagnosticLesson {
            id: "seed_prop_interpenetration".into(),
            symptom: "Two solid props clip through each other (Clearance error)".into(),
            check_kind: Some(VerifyCheckKind::Clearance),
            root_cause: "Overlapping XZ footprints when placing multiple props near a focal point".into(),
            fix_strategy: "Add `MinClearance { a, b, min_gap_m: 0.15 }` to `splax layout solve` and lock the hero centerpiece".into(),
            tags: vec!["clearance".into(), "overlap".into(), "collision".into()],
        },
        DiagnosticLesson {
            id: "seed_overexposed_bloom".into(),
            symptom: "RenderHealth reports >12% overexposed pixels or washed-out highlights".into(),
            check_kind: None,
            root_cause: "Combined DirectionalLight intensity, SkyLight bounce, and emissive/bloom gain exceeded HDR knee".into(),
            fix_strategy: "Lower sun intensity or exposure_ev by 0.5-1.0 EV and keep bloom_intensity <= 0.25 before re-checking `splax inspect health`".into(),
            tags: vec!["lookdev".into(), "lighting".into(), "exposure".into(), "health".into()],
        },
        DiagnosticLesson {
            id: "seed_flat_silhouette".into(),
            symptom: "Multi-view entity sheet shows weak silhouette readability from side or top angles".into(),
            check_kind: None,
            root_cause: "Single primitive box/sphere without bevels, secondary trim, or negative-space CSG cuts".into(),
            fix_strategy: "Compose primary mass + secondary trim (`ArchBuild` / `GeoForm` / `CsgGroup` Subtract) and add `S.brush` edge wear".into(),
            tags: vec!["silhouette".into(), "hero".into(), "csg".into(), "lookdev".into()],
        },
        DiagnosticLesson {
            id: "seed_arch_facade_alignment".into(),
            symptom: "Modular walls, arches, and pillars leave seams or misaligned corners".into(),
            check_kind: Some(VerifyCheckKind::Connectivity),
            root_cause: "Ad-hoc translations instead of socket-based modular snapping".into(),
            fix_strategy: "Query `state-graph` sockets (`left`, `right`, `top`, `doorway`) and snap modules via `SnapSocket`".into(),
            tags: vec!["arch".into(), "modular".into(), "socket".into(), "snap".into()],
        },
    ]
}

fn sanitize_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_whitespace() || ch == '/' || ch == '.' {
            out.push('_');
        }
    }
    if out.is_empty() {
        "recipe".to_string()
    } else {
        out
    }
}

pub fn save_recipe(workspace_root: &Path, mut recipe: ModelingRecipe) -> Result<PathBuf, String> {
    recipe.id = sanitize_id(&recipe.id);
    let dir = recipes_dir(workspace_root);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed creating recipes dir '{}': {e}", dir.display()))?;
    let path = dir.join(format!("{}.recipe.json", recipe.id));
    let json = serde_json::to_string_pretty(&recipe)
        .map_err(|e| format!("Failed serializing recipe: {e}"))?;
    std::fs::write(&path, json)
        .map_err(|e| format!("Failed writing recipe '{}': {e}", path.display()))?;
    Ok(path)
}

pub fn list_recipes(workspace_root: &Path) -> Result<Vec<ModelingRecipe>, String> {
    let dir = recipes_dir(workspace_root);
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let entries = std::fs::read_dir(&dir)
        .map_err(|e| format!("Failed reading '{}': {e}", dir.display()))?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("json") {
            if let Ok(text) = std::fs::read_to_string(&p) {
                if let Ok(recipe) = serde_json::from_str::<ModelingRecipe>(&text) {
                    out.push(recipe);
                }
            }
        }
    }
    out.sort_by(|a, b| b.verified_score.total_cmp(&a.verified_score).then_with(|| a.name.cmp(&b.name)));
    Ok(out)
}

pub fn ensure_lessons_seeded(workspace_root: &Path) -> Result<PathBuf, String> {
    let path = lessons_file(workspace_root);
    if path.exists() {
        return Ok(path);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating memory dir '{}': {e}", parent.display()))?;
    }
    let mut buf = String::new();
    for lesson in builtin_seed_lessons() {
        let line = serde_json::to_string(&lesson)
            .map_err(|e| format!("Failed serializing seed lesson: {e}"))?;
        buf.push_str(&line);
        buf.push('\n');
    }
    std::fs::write(&path, buf)
        .map_err(|e| format!("Failed writing '{}': {e}", path.display()))?;
    Ok(path)
}

pub fn append_lesson(workspace_root: &Path, lesson: &DiagnosticLesson) -> Result<PathBuf, String> {
    let path = ensure_lessons_seeded(workspace_root)?;
    let line = serde_json::to_string(lesson)
        .map_err(|e| format!("Failed serializing lesson: {e}"))?;
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("Failed opening '{}': {e}", path.display()))?;
    writeln!(f, "{line}").map_err(|e| format!("Failed appending lesson: {e}"))?;
    Ok(path)
}

pub fn load_lessons(workspace_root: &Path) -> Result<Vec<DiagnosticLesson>, String> {
    let path = lessons_file(workspace_root);
    if !path.exists() {
        return Ok(builtin_seed_lessons());
    }
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(lesson) = serde_json::from_str::<DiagnosticLesson>(trimmed) {
            out.push(lesson);
        }
    }
    Ok(out)
}

fn score_query_match(query_terms: &[String], fields: &[&str]) -> usize {
    if query_terms.is_empty() {
        return 1;
    }
    let haystack = fields.join(" ").to_ascii_lowercase();
    query_terms
        .iter()
        .filter(|term| !term.is_empty() && haystack.contains(term.as_str()))
        .count()
}

/// Search both verified procedural recipes and accumulated diagnostic lessons by keyword/tag.
pub fn search_memory(
    workspace_root: &Path,
    query: &str,
    limit: usize,
) -> Result<MemorySearchResult, String> {
    let limit = limit.max(1);
    let terms: Vec<String> = query
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let mut scored_recipes: Vec<(usize, ModelingRecipe)> = list_recipes(workspace_root)?
        .into_iter()
        .filter_map(|r| {
            let tags_joined = r.tags.join(" ");
            let sc = score_query_match(&terms, &[&r.id, &r.name, &r.summary, &tags_joined]);
            if sc > 0 { Some((sc, r)) } else { None }
        })
        .collect();
    scored_recipes.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.verified_score.total_cmp(&a.1.verified_score))
    });
    let recipes = scored_recipes.into_iter().take(limit).map(|(_, r)| r).collect();

    let mut scored_lessons: Vec<(usize, DiagnosticLesson)> = load_lessons(workspace_root)?
        .into_iter()
        .filter_map(|l| {
            let tags_joined = l.tags.join(" ");
            let sc = score_query_match(
                &terms,
                &[&l.id, &l.symptom, &l.root_cause, &l.fix_strategy, &tags_joined],
            );
            if sc > 0 { Some((sc, l)) } else { None }
        })
        .collect();
    scored_lessons.sort_by(|a, b| b.0.cmp(&a.0));
    let lessons = scored_lessons.into_iter().take(limit).map(|(_, l)| l).collect();

    Ok(MemorySearchResult {
        query: query.to_string(),
        recipes,
        lessons,
    })
}
