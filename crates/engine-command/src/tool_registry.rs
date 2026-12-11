//! Unified SplaX Toolset Registry (SSOT), Effect Access Modes & Capability Scopes.
//!
//! Combines UE 5.9's reflection-driven `ToolsetRegistry` (`ToolAccessMode`),
//! UE 6.0 / Verse's explicit effect discipline, and DeepSeek Harness / Anthropic's
//! Progressive Disclosure (`splax_tool_search` + `splax_describe`) so external Agents
//! never suffer from 2,000-tool context bloat or opaque `{ "type": "object" }` schemas.

use crate::command::{CameraPatch, EngineCommand, EngineQuery, RenderSettingsPatch};
use engine_ecs::registry::global_component_registry;
use engine_ecs::validation::{AgentDiagnostic, ValidationMode, suggest_closest};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_scene::layout_solver::SpatialConstraint;
use engine_scene::verifier::VerificationConfig;
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};

/// Explicit side-effect classification for every EngineCommand, RPC method, and MCP tool.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ToolAccessMode {
    /// Pure read-only query, visual inspection, verification, or schema discovery.
    Read,
    /// Mutates scene ECS entities, transforms, layout, lighting, camera, or render settings.
    SceneWrite,
    /// Executes sandboxed Luau scripts, authoring PTC transactions, or simulation steps.
    ScriptExec,
    /// Writes or imports/exports project files, scenes, prefabs, or assets on disk.
    AssetWrite,
    /// High-privilege workspace/system/override operation (session config, force unlock, reset).
    Admin,
}

impl ToolAccessMode {
    pub fn badge(self) -> &'static str {
        match self {
            Self::Read => "READ",
            Self::SceneWrite => "WRITE",
            Self::ScriptExec => "PTC/SCRIPT",
            Self::AssetWrite => "ASSET",
            Self::Admin => "ADMIN",
        }
    }
}

/// Session-level capability fence enforced inside `CommandBus` & `EngineHost::handle_rpc`
/// (prevents local control-plane privilege escalation / CVE-2026-82533 class bypasses).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityScope {
    /// Strictly read-only: blocks all scene/script/asset mutations (also serves as Studio Emergency Freeze).
    ReadOnly,
    /// Allows read + scene authoring (spawn/patch/delete/layout/checkpoint/rollback), blocks script exec & disk writes.
    SceneAuthor,
    /// Allows read + scene authoring + sandboxed Luau PTC & script execution/testing.
    ScriptAuthor,
    /// Full authoring & persistence access (still honors human entity locks unless explicitly overridden).
    #[default]
    FullControl,
}

impl CapabilityScope {
    pub const ALL: [CapabilityScope; 4] = [
        Self::ReadOnly,
        Self::SceneAuthor,
        Self::ScriptAuthor,
        Self::FullControl,
    ];

    pub fn allows(self, mode: ToolAccessMode) -> bool {
        match self {
            Self::ReadOnly => matches!(mode, ToolAccessMode::Read),
            Self::SceneAuthor => matches!(mode, ToolAccessMode::Read | ToolAccessMode::SceneWrite),
            Self::ScriptAuthor => matches!(
                mode,
                ToolAccessMode::Read | ToolAccessMode::SceneWrite | ToolAccessMode::ScriptExec
            ),
            Self::FullControl => true,
        }
    }

    /// Intersect two scopes (a caller may downgrade its own scope, never escalate above host scope).
    pub fn intersect(self, requested: CapabilityScope) -> CapabilityScope {
        if self <= requested { self } else { requested }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ReadOnly => "ReadOnly (Freeze)",
            Self::SceneAuthor => "SceneAuthor",
            Self::ScriptAuthor => "ScriptAuthor (+PTC)",
            Self::FullControl => "FullControl",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::SceneAuthor => "scene_author",
            Self::ScriptAuthor => "script_author",
            Self::FullControl => "full_control",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "read_only" | "readonly" | "read" | "freeze" => Some(Self::ReadOnly),
            "scene_author" | "scene" | "author" => Some(Self::SceneAuthor),
            "script_author" | "script" | "ptc" => Some(Self::ScriptAuthor),
            "full_control" | "full" | "admin" => Some(Self::FullControl),
            _ => None,
        }
    }
}

/// Authoritative execution guardrails passed into `CommandBus`.
#[derive(Clone, Debug)]
pub struct ExecutionPolicy {
    pub validation: ValidationMode,
    pub scope: CapabilityScope,
    pub locked_entities: HashSet<u64>,
    pub allow_locked_override: bool,
    pub dry_run: bool,
}

impl Default for ExecutionPolicy {
    fn default() -> Self {
        Self {
            validation: ValidationMode::Strict,
            scope: CapabilityScope::FullControl,
            locked_entities: HashSet::new(),
            allow_locked_override: false,
            dry_run: false,
        }
    }
}

impl ExecutionPolicy {
    pub fn lenient_ui() -> Self {
        Self {
            validation: ValidationMode::Lenient,
            scope: CapabilityScope::FullControl,
            locked_entities: HashSet::new(),
            allow_locked_override: true,
            dry_run: false,
        }
    }
}

/// Compact tool summary returned by `splax_tool_search` (token-efficient progressive disclosure).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ToolSummary {
    pub name: String,
    pub domain: String,
    pub access_mode: ToolAccessMode,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpc_method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cli_hint: Option<String>,
}

/// Full tool specification stored in `ToolRegistry` (SSOT for MCP, OpenRPC, CLI & PTC discovery).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ToolDescriptor {
    pub name: String,
    pub domain: String,
    pub access_mode: ToolAccessMode,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rpc_method: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cli_hint: Option<String>,
    pub input_schema: Value,
    pub minimal_example: Value,
}

/// Deterministic, canonically sorted Single-Source-of-Truth Toolset Registry.
#[derive(Clone, Debug, Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, ToolDescriptor>,
}

impl ToolRegistry {
    pub fn builtin() -> Self {
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut reg = Self::default();

        // ── Discovery & Meta ───────────────────────────────────────────────
        reg.register(ToolDescriptor {
            name: "splax_tool_search".into(),
            domain: "discovery".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Search SplaX ToolRegistry & 61 ECS components by keyword or domain without bloating context.".into(),
            rpc_method: Some("engine.tool_search".into()),
            cli_hint: Some("splax schema dump components".into()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Keyword to match tool/component names & descriptions" },
                    "domain": { "type": "string", "description": "Optional domain filter (discovery|scene|modeling|layout|inspect|ptc|script|pipeline|render|gameplay)" },
                    "limit": { "type": "integer", "default": 12 }
                }
            }),
            minimal_example: json!({ "query": "arch", "limit": 8 }),
        });

        reg.register(ToolDescriptor {
            name: "splax_describe".into(),
            domain: "discovery".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Fetch exact JSON Schema + copy-pasteable minimal valid JSON example for any component, tool, command, rpc, constraint, or Luau PTC API.".into(),
            rpc_method: Some("engine.tool_describe".into()),
            cli_hint: Some("splax schema dump <target>".into()),
            input_schema: json!({
                "type": "object",
                "required": ["kind", "name"],
                "properties": {
                    "kind": { "type": "string", "enum": ["component", "tool", "command", "rpc", "constraint", "ptc", "schema"] },
                    "name": { "type": "string", "description": "Exact identifier (e.g. 'arch_build', 'pixel_material', 'ptc', 'SpatialConstraint')" }
                }
            }),
            minimal_example: json!({ "kind": "component", "name": "arch_build" }),
        });

        // ── Sandboxed Luau Authoring PTC & Atomic Batch ───────────────────
        reg.register(ToolDescriptor {
            name: "splax_ptc_luau".into(),
            domain: "ptc".into(),
            access_mode: ToolAccessMode::ScriptExec,
            summary: "Execute a sandboxed Luau Authoring PTC script (query + loops + spawn/patch/layout/verify) inside ONE atomic undoable transaction with optional dry_run.".into(),
            rpc_method: Some("engine.ptc_run".into()),
            cli_hint: Some("splax ptc run --inline \"...\" [--dry-run]".into()),
            input_schema: json!({
                "type": "object",
                "required": ["script"],
                "properties": {
                    "script": { "type": "string", "description": "Sandboxed Luau script using global `ptc` table; return a compact table summary." },
                    "dry_run": { "type": "boolean", "default": false, "description": "Execute full script + validations, then roll back cleanly with zero side effects." },
                    "max_spawns": { "type": "integer", "default": 256, "description": "Safety cap on entities spawned within this transaction (max 500)." }
                }
            }),
            minimal_example: json!({
                "script": "local id = ptc.spawn({ name = 'Lantern', transform = { pos = {0, 1, 0}, rot_deg = {0,0,0}, scale = {1,1,1} }, components = { point_light = { intensity = 4.0, radius = 8.0 } } })\nreturn { spawned = id }",
                "dry_run": true
            }),
        });

        reg.register(ToolDescriptor {
            name: "splax_exec_batch".into(),
            domain: "scene".into(),
            access_mode: ToolAccessMode::SceneWrite,
            summary: "Execute a JSON array of typed EngineCommands as ONE atomic undoable transaction with strict validation, human-lock enforcement, and optional dry_run.".into(),
            rpc_method: Some("engine.batch".into()),
            cli_hint: Some("splax --attach auto ...".into()),
            input_schema: json!({
                "type": "object",
                "required": ["commands"],
                "properties": {
                    "label": { "type": "string", "default": "Agent Batch" },
                    "commands": { "type": "array", "items": serde_json::to_value(schema_for!(EngineCommand)).unwrap_or_else(|_| json!({"type": "object"})) },
                    "dry_run": { "type": "boolean", "default": false }
                }
            }),
            minimal_example: json!({
                "label": "Create Light",
                "dry_run": true,
                "commands": [{ "type": "checkpoint", "name": "before_edit" }]
            }),
        });

        // ── Scene Grounding, Verification & Validation ────────────────────
        reg.register(ToolDescriptor {
            name: "splax_state_graph".into(),
            domain: "inspect".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Read-only compact deterministic SceneStateGraph (entities, transforms, world AABBs, ArchBuild sockets, inferred on_top_of relations).".into(),
            rpc_method: Some("engine.state_graph".into()),
            cli_hint: Some("splax inspect state-graph".into()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "max_entities": { "type": "integer", "description": "Optional entity budget cap for large scenes" }
                }
            }),
            minimal_example: json!({}),
        });

        reg.register(ToolDescriptor {
            name: "splax_scene_validate".into(),
            domain: "verify".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Run strict SceneIntegrity & ResourceBudget checks (unregistered ghost components, missing res:// assets/scripts, NaN/zero-scale transforms, hierarchy cycles, missing camera/light).".into(),
            rpc_method: Some("engine.scene_validate".into()),
            cli_hint: Some("splax scene validate".into()),
            input_schema: json!({ "type": "object", "properties": {} }),
            minimal_example: json!({}),
        });

        reg.register(ToolDescriptor {
            name: "splax_verify_scene".into(),
            domain: "verify".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Run deterministic multi-level verification (SceneIntegrity, Geometry, Support, Clearance, Connectivity, ScaleProportion, ResourceBudget, optional PhysicsStability).".into(),
            rpc_method: Some("engine.verify_scene".into()),
            cli_hint: Some("splax verify --checks fast".into()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "checks": { "type": "string", "default": "fast", "description": "fast | all | comma-separated: integrity,geometry,support,clearance,connectivity,scale,budget,physics" },
                    "float_tol": { "type": "number", "default": 0.15 },
                    "max_pen": { "type": "number", "default": 0.08 },
                    "record_checkpoint": { "type": "string" }
                }
            }),
            minimal_example: json!({ "checks": "fast" }),
        });

        reg.register(ToolDescriptor {
            name: "splax_layout_solve".into(),
            domain: "layout".into(),
            access_mode: ToolAccessMode::SceneWrite,
            summary: "Declarative relational spatial solver (OnTopOf, GroundSnap, FlushAgainst, SnapSocket, Facing, MinClearance, KeepInsideBounds, DistributeAlongSpline). Respects human locks.".into(),
            rpc_method: Some("engine.layout_solve".into()),
            cli_hint: Some("splax layout solve --constraints constraints.json".into()),
            input_schema: json!({
                "type": "object",
                "required": ["constraints"],
                "properties": {
                    "constraints": {
                        "type": "array",
                        "items": serde_json::to_value(schema_for!(SpatialConstraint)).unwrap_or_else(|_| json!({"type": "object"}))
                    },
                    "locked_entities": { "type": "array", "items": { "type": "integer" } },
                    "iterations": { "type": "integer", "default": 8 }
                }
            }),
            minimal_example: json!({
                "constraints": [{ "type": "ground_snap", "entity": { "name": "HeroStoneArch" }, "ground_y": 0.0 }],
                "iterations": 8
            }),
        });

        // ── Entity Mutations ──────────────────────────────────────────────
        reg.register(ToolDescriptor {
            name: "splax_spawn_entity".into(),
            domain: "scene".into(),
            access_mode: ToolAccessMode::SceneWrite,
            summary: "Spawn a new SplaX entity from an EntityBlueprint JSON with strict component & field validation (undoable).".into(),
            rpc_method: Some("engine.exec".into()),
            cli_hint: Some("splax scene entity-spawn '<json>'".into()),
            input_schema: json!({
                "type": "object",
                "required": ["blueprint"],
                "properties": {
                    "blueprint": serde_json::to_value(schema_for!(EntityBlueprint)).unwrap_or_else(|_| json!({"type": "object"})),
                    "dry_run": { "type": "boolean", "default": false }
                }
            }),
            minimal_example: json!({
                "blueprint": {
                    "name": "WarmTorch",
                    "transform": { "pos": [0.0, 2.0, 0.0], "rot_deg": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0] },
                    "components": { "point_light": { "color": [1.0, 0.7, 0.4], "intensity": 3.5, "radius": 8.0 } }
                }
            }),
        });

        reg.register(ToolDescriptor {
            name: "splax_patch_entity".into(),
            domain: "scene".into(),
            access_mode: ToolAccessMode::SceneWrite,
            summary: "Patch an entity's transform, name, active state, or components with RFC-7396 merge_components support (default true) and strict validation. Honors human locks.".into(),
            rpc_method: Some("engine.exec".into()),
            cli_hint: Some("splax scene entity-patch <id> '<json>'".into()),
            input_schema: json!({
                "type": "object",
                "required": ["id", "patch"],
                "properties": {
                    "id": { "type": "integer" },
                    "patch": serde_json::to_value(schema_for!(EntityPatch)).unwrap_or_else(|_| json!({"type": "object"})),
                    "merge_components": { "type": "boolean", "default": true },
                    "force": { "type": "boolean", "default": false },
                    "dry_run": { "type": "boolean", "default": false }
                }
            }),
            minimal_example: json!({
                "id": 1,
                "merge_components": true,
                "patch": { "components": { "point_light": { "intensity": 5.0 } } }
            }),
        });

        reg.register(ToolDescriptor {
            name: "splax_delete_entity".into(),
            domain: "scene".into(),
            access_mode: ToolAccessMode::SceneWrite,
            summary: "Delete an entity by ID (undoable). Refuses to delete human-locked entities.".into(),
            rpc_method: Some("engine.exec".into()),
            cli_hint: Some("splax scene entity-delete <id>".into()),
            input_schema: json!({
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "integer" },
                    "dry_run": { "type": "boolean", "default": false }
                }
            }),
            minimal_example: json!({ "id": 12 }),
        });

        reg.register(ToolDescriptor {
            name: "splax_save_scene".into(),
            domain: "scene".into(),
            access_mode: ToolAccessMode::AssetWrite,
            summary: "Persist the current live or offline MCP scene state to a Schema v1 .ron or .json file.".into(),
            rpc_method: Some("engine.scene_save".into()),
            cli_hint: Some("splax scene save <path.ron>".into()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional target .ron/.json path (defaults to active --scene in offline mode)" }
                }
            }),
            minimal_example: json!({ "path": "scenes/my_scene.ron" }),
        });

        // ── Checkpoints, Visual Observers, Harness Status & Memory ────────
        reg.register(ToolDescriptor {
            name: "splax_checkpoint".into(),
            domain: "harness".into(),
            access_mode: ToolAccessMode::SceneWrite,
            summary: "Create a named rollback checkpoint (persisted into active Harness session when present).".into(),
            rpc_method: Some("engine.exec".into()),
            cli_hint: Some("splax --attach auto history checkpoint <name>".into()),
            input_schema: json!({
                "type": "object",
                "required": ["name"],
                "properties": { "name": { "type": "string" } }
            }),
            minimal_example: json!({ "name": "before_courtyard_edit" }),
        });

        reg.register(ToolDescriptor {
            name: "splax_rollback".into(),
            domain: "harness".into(),
            access_mode: ToolAccessMode::SceneWrite,
            summary: "Roll back scene cleanly to a previously created named checkpoint.".into(),
            rpc_method: Some("engine.exec".into()),
            cli_hint: Some("splax --attach auto history rollback <name>".into()),
            input_schema: json!({
                "type": "object",
                "required": ["name"],
                "properties": { "name": { "type": "string" } }
            }),
            minimal_example: json!({ "name": "before_courtyard_edit" }),
        });

        reg.register(ToolDescriptor {
            name: "splax_inspect_entity_sheet".into(),
            domain: "inspect".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Render a read-only 2x2 FRONT/RIGHT/TOP/ISO labeled multi-view PNG tightly framed around a target entity without mutating MainCamera.".into(),
            rpc_method: Some("engine.inspect_entity_sheet".into()),
            cli_hint: Some("splax inspect entity-sheet --entity <id|name> --out sheet.png".into()),
            input_schema: json!({
                "type": "object",
                "required": ["entity", "out"],
                "properties": {
                    "entity": { "type": "string" },
                    "out": { "type": "string" },
                    "tile_w": { "type": "integer", "default": 320 },
                    "tile_h": { "type": "integer", "default": 240 },
                    "isolate": { "type": "boolean", "default": false }
                }
            }),
            minimal_example: json!({ "entity": "HeroStoneArch", "out": "arch_4view.png", "isolate": true }),
        });

        reg.register(ToolDescriptor {
            name: "splax_inspect_id_map".into(),
            domain: "inspect".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Render color-coded Entity-ID overlay PNG with stamped #ID badges and return JSON legend.".into(),
            rpc_method: Some("engine.inspect_id_map".into()),
            cli_hint: Some("splax inspect id-map --out id_map.png".into()),
            input_schema: json!({
                "type": "object",
                "required": ["out"],
                "properties": {
                    "out": { "type": "string" },
                    "width": { "type": "integer", "default": 640 },
                    "height": { "type": "integer", "default": 360 }
                }
            }),
            minimal_example: json!({ "out": "id_map.png" }),
        });

        reg.register(ToolDescriptor {
            name: "splax_inspect_compare".into(),
            domain: "inspect".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Compose a BEFORE | AFTER | DIFF 3-panel visual comparison PNG and return RMSE metrics.".into(),
            rpc_method: None,
            cli_hint: Some("splax inspect compare --before a.png --after b.png --out diff.png".into()),
            input_schema: json!({
                "type": "object",
                "required": ["before", "after", "out"],
                "properties": {
                    "before": { "type": "string" },
                    "after": { "type": "string" },
                    "out": { "type": "string" }
                }
            }),
            minimal_example: json!({ "before": "v1.png", "after": "v2.png", "out": "diff.png" }),
        });

        reg.register(ToolDescriptor {
            name: "splax_render_health".into(),
            domain: "inspect".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Audit Final frame luminance, exposure clipping, and NanInfDetector pass for NaN/Inf glitches.".into(),
            rpc_method: Some("engine.inspect_health".into()),
            cli_hint: Some("splax inspect health".into()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "width": { "type": "integer", "default": 480 },
                    "height": { "type": "integer", "default": 270 }
                }
            }),
            minimal_example: json!({ "width": 480, "height": 270 }),
        });

        reg.register(ToolDescriptor {
            name: "splax_pipeline_status".into(),
            domain: "harness".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Inspect active Harness session (goal, stage, FeatureContracts, locked entities, human spatial pins, best checkpoint, and recent monitor KPIs).".into(),
            rpc_method: Some("engine.harness_monitor".into()),
            cli_hint: Some("splax pipeline status".into()),
            input_schema: json!({ "type": "object", "properties": {} }),
            minimal_example: json!({}),
        });

        reg.register(ToolDescriptor {
            name: "splax_memory_search".into(),
            domain: "harness".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Search `.splax/memory/` for reusable verified ModelingRecipes and accumulated DiagnosticLessons.".into(),
            rpc_method: None,
            cli_hint: Some("splax pipeline memory-search --query \"floating support\"".into()),
            input_schema: json!({
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": { "type": "string" },
                    "limit": { "type": "integer", "default": 5 }
                }
            }),
            minimal_example: json!({ "query": "floating support", "limit": 5 }),
        });

        // ── Extensible Workflow Engine (Unreal Canvas Paradigm) ────────────
        reg.register(ToolDescriptor {
            name: "splax_workflow_list".into(),
            domain: "workflow".into(),
            access_mode: ToolAccessMode::Read,
            summary: "List built-in and custom `.splax/workflows/*.workflow.json` workflow templates plus active workflow run summary.".into(),
            rpc_method: Some("engine.harness_workflow".into()),
            cli_hint: Some("splax workflow list".into()),
            input_schema: json!({ "type": "object", "properties": {} }),
            minimal_example: json!({}),
        });

        reg.register(ToolDescriptor {
            name: "splax_workflow_init".into(),
            domain: "workflow".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Initialize a strict extensible workflow run (e.g. `modeling_strict`: Design -> Reference -> Modeling -> Verify/Rework -> Finalize, or `gameplay_feature`).".into(),
            rpc_method: Some("engine.harness_workflow".into()),
            cli_hint: Some("splax workflow init --template modeling_strict --goal \"Hero stone arch\" --req \"Grounded on plaza\"".into()),
            input_schema: json!({
                "type": "object",
                "required": ["goal"],
                "properties": {
                    "template": { "type": "string", "default": "modeling_strict" },
                    "goal": { "type": "string" },
                    "run_id": { "type": "string" },
                    "style": { "type": "string", "default": "smooth_3dgs" },
                    "requirements": { "type": "array", "items": { "type": "string" } }
                }
            }),
            minimal_example: json!({
                "template": "modeling_strict",
                "goal": "Stylized stone archway hero prop",
                "requirements": ["Arch pillars grounded cleanly on courtyard plaza"]
            }),
        });

        reg.register(ToolDescriptor {
            name: "splax_workflow_status".into(),
            domain: "workflow".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Inspect active WorkflowRun node, allowed CapabilityScope, attached reference images/artifacts, exit gate criteria, and unresolved ReworkTickets.".into(),
            rpc_method: Some("engine.harness_workflow".into()),
            cli_hint: Some("splax workflow status".into()),
            input_schema: json!({ "type": "object", "properties": {} }),
            minimal_example: json!({}),
        });

        reg.register(ToolDescriptor {
            name: "splax_workflow_attach_artifact".into(),
            domain: "workflow".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Attach a DesignDoc, ReferenceImage (PNG/JPG), ViewportCapture, EntitySheet, Checkpoint, or Note to a Workflow Canvas card.".into(),
            rpc_method: Some("engine.harness_workflow".into()),
            cli_hint: Some("splax workflow attach --node reference --kind reference_image --title \"Front Concept\" --path refs/front.png".into()),
            input_schema: json!({
                "type": "object",
                "required": ["kind", "title"],
                "properties": {
                    "node": { "type": "string", "description": "Target node id (defaults to current node)" },
                    "kind": { "type": "string", "enum": ["design_doc", "reference_image", "viewport_capture", "entity_sheet", "verification_report", "checkpoint", "script_file", "note"] },
                    "title": { "type": "string" },
                    "path": { "type": "string", "description": "Local file path to image/document artifact" },
                    "text": { "type": "string", "description": "Optional inline markdown/text content" },
                    "capture_viewport": { "type": "boolean", "default": false, "description": "Capture live Studio viewport PNG as this artifact" }
                }
            }),
            minimal_example: json!({
                "node": "reference",
                "kind": "reference_image",
                "title": "Arch Concept Front",
                "path": "refs/arch_front.png"
            }),
        });

        reg.register(ToolDescriptor {
            name: "splax_workflow_advance".into(),
            domain: "workflow".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Evaluate current workflow node's exit gate and advance. At VerificationGate, runs deterministic sensors and automatically triggers OnFailRework back to Modeling if failed.".into(),
            rpc_method: Some("engine.harness_workflow".into()),
            cli_hint: Some("splax workflow advance".into()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "note": { "type": "string" },
                    "approve": { "type": "boolean", "default": false, "description": "Human Director approval flag when operating interactively" }
                }
            }),
            minimal_example: json!({ "note": "Completed initial blockout and silhouette" }),
        });

        reg
    }

    pub fn register(&mut self, desc: ToolDescriptor) {
        self.tools.insert(desc.name.clone(), desc);
    }

    pub fn get(&self, name: &str) -> Option<&ToolDescriptor> {
        self.tools.get(name)
    }

    pub fn names(&self) -> Vec<&str> {
        self.tools.keys().map(|s| s.as_str()).collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = &ToolDescriptor> {
        self.tools.values()
    }

    pub fn search(&self, query: &str, domain: Option<&str>, limit: usize) -> Value {
        let q = query.trim().to_ascii_lowercase();
        let dom = domain.map(|d| d.trim().to_ascii_lowercase());
        let cap = limit.clamp(1, 50);

        let mut matched_tools: Vec<ToolSummary> = self
            .tools
            .values()
            .filter(|t| {
                if let Some(ref d) = dom {
                    if t.domain.to_ascii_lowercase() != *d {
                        return false;
                    }
                }
                q.is_empty()
                    || t.name.to_ascii_lowercase().contains(&q)
                    || t.domain.to_ascii_lowercase().contains(&q)
                    || t.summary.to_ascii_lowercase().contains(&q)
                    || t.rpc_method
                        .as_deref()
                        .map(|r| r.to_ascii_lowercase().contains(&q))
                        .unwrap_or(false)
            })
            .take(cap)
            .map(|t| ToolSummary {
                name: t.name.clone(),
                domain: t.domain.clone(),
                access_mode: t.access_mode,
                summary: t.summary.clone(),
                rpc_method: t.rpc_method.clone(),
                cli_hint: t.cli_hint.clone(),
            })
            .collect();

        let comp_reg = global_component_registry();
        let matched_components: Vec<Value> = comp_reg
            .iter()
            .filter(|c| {
                let m = c.meta();
                q.is_empty()
                    || m.type_id.to_ascii_lowercase().contains(&q)
                    || m.display_name.to_ascii_lowercase().contains(&q)
                    || m.category.to_ascii_lowercase().contains(&q)
            })
            .take(cap)
            .map(|c| {
                let m = c.meta();
                json!({
                    "type_id": m.type_id,
                    "display_name": m.display_name,
                    "category": m.category,
                    "is_spatial_visual": m.is_spatial_visual,
                })
            })
            .collect();

        matched_tools.sort_by(|a, b| a.name.cmp(&b.name));
        json!({
            "query": query,
            "domain": domain,
            "tools": matched_tools,
            "components": matched_components,
            "hint": "Call splax_describe(kind='component'|'tool'|'ptc', name='<id>') to retrieve exact JSON Schema and a minimal valid example."
        })
    }

    /// Progressive-disclosure SSOT lookup returning exact schema + minimal copy-pasteable example.
    pub fn describe(&self, kind: &str, name: &str) -> Result<Value, AgentDiagnostic> {
        let k = kind.trim().to_ascii_lowercase();
        match k.as_str() {
            "component" | "comp" => {
                let reg = global_component_registry();
                if let Some(refl) = reg.get(name) {
                    let m = refl.meta();
                    Ok(json!({
                        "kind": "component",
                        "type_id": m.type_id,
                        "display_name": m.display_name,
                        "category": m.category,
                        "triggers_asset_rebuild": m.triggers_asset_rebuild,
                        "is_spatial_visual": m.is_spatial_visual,
                        "minimal_example": refl.default_value(),
                        "schema": refl.json_schema(),
                    }))
                } else {
                    Err(AgentDiagnostic::unknown_component(
                        format!("describe.component.{name}"),
                        name,
                        reg.type_ids(),
                    ))
                }
            }
            "tool" | "mcp" => {
                if let Some(desc) = self.get(name) {
                    Ok(serde_json::to_value(desc).unwrap_or_default())
                } else {
                    let valid = self.names();
                    let sugg = suggest_closest(name, &valid, 4);
                    Err(AgentDiagnostic::new(
                        "UNKNOWN_TOOL",
                        format!("describe.tool.{name}"),
                        format!("Tool '{name}' not found in ToolRegistry."),
                        sugg,
                        "Call splax_tool_search(query='') to browse registered tools.",
                    ))
                }
            }
            "rpc" => {
                if let Some(desc) = self
                    .tools
                    .values()
                    .find(|t| t.rpc_method.as_deref() == Some(name))
                {
                    Ok(json!({
                        "kind": "rpc",
                        "method": name,
                        "access_mode": desc.access_mode,
                        "summary": desc.summary,
                        "input_schema": desc.input_schema,
                        "minimal_example": desc.minimal_example,
                    }))
                } else {
                    Ok(json!({
                        "kind": "rpc",
                        "method": name,
                        "access_mode": classify_rpc_access_mode(name),
                        "schema": rpc_params_schema_for_method(name),
                    }))
                }
            }
            "command" | "cmd" => Ok(json!({
                "kind": "command",
                "name": name,
                "schema": schema_for!(EngineCommand),
            })),
            "constraint" | "layout" => Ok(json!({
                "kind": "constraint",
                "name": name,
                "schema": schema_for!(SpatialConstraint),
                "minimal_examples": [
                    { "type": "ground_snap", "entity": { "name": "Crate" }, "ground_y": 0.0 },
                    { "type": "on_top_of", "subject": { "name": "Lantern" }, "support": { "name": "Pedestal" }, "margin": 0.0 },
                    { "type": "min_clearance", "a": { "name": "CrateA" }, "b": { "name": "CrateB" }, "min_distance": 0.2 }
                ]
            })),
            "ptc" | "luau_ptc" => Ok(ptc_api_reference_doc()),
            "schema" => crate::schema::try_dump_schema(name).map_err(|msg| {
                AgentDiagnostic::new(
                    "UNKNOWN_SCHEMA_TARGET",
                    format!("describe.schema.{name}"),
                    msg,
                    suggest_closest(name, crate::schema::SCHEMA_TARGETS, 4),
                    format!("Valid targets: {}", crate::schema::SCHEMA_TARGETS.join(", ")),
                )
            }),
            other => Err(AgentDiagnostic::new(
                "INVALID_DESCRIBE_KIND",
                "kind",
                format!("Unsupported describe kind '{other}'."),
                suggest_closest(other, &["component", "tool", "command", "rpc", "constraint", "ptc", "schema"], 4),
                "Use one of: component, tool, command, rpc, constraint, ptc, schema.",
            )),
        }
    }
}

/// Self-documenting API specification for Sandboxed Luau Authoring PTC (`splax_ptc_luau`).
pub fn ptc_api_reference_doc() -> Value {
    json!({
        "kind": "ptc",
        "name": "splax_ptc_luau",
        "sandbox_limits": {
            "stdlib": "ALL_SAFE (no os/io/debug)",
            "memory_limit_mb": 16,
            "instruction_budget": 500_000,
            "max_spawns_per_tx": 500,
            "atomicity": "Single CommandBus snapshot transaction; any error rolls back all edits cleanly."
        },
        "global_table": "ptc",
        "functions": [
            { "sig": "ptc.state_graph() -> table", "mode": "read", "desc": "Compact deterministic SceneStateGraph (entities, AABBs, sockets, relations)" },
            { "sig": "ptc.entities(tag?: string) -> { EntitySummary }", "mode": "read", "desc": "List entities optionally filtered by tag" },
            { "sig": "ptc.get(id_or_name: number | string) -> EntityBlueprint?", "mode": "read", "desc": "Inspect full EntityBlueprint by EntityId or exact name" },
            { "sig": "ptc.describe(kind: string, name: string) -> table", "mode": "read", "desc": "Inspect component/tool schema and minimal_example inside Luau" },
            { "sig": "ptc.verify(checks?: string) -> VerificationReport", "mode": "read", "desc": "Run deterministic verifier ('fast' | 'all' | 'integrity,support,...')" },
            { "sig": "ptc.spawn(blueprint: table) -> number", "mode": "scene_write", "desc": "Strict-validated entity spawn; returns new EntityId" },
            { "sig": "ptc.patch(id: number, patch: table, merge?: boolean) -> table", "mode": "scene_write", "desc": "Strict-validated entity patch (merge_components defaults to true!)" },
            { "sig": "ptc.delete(id: number) -> boolean", "mode": "scene_write", "desc": "Delete entity (honors human locks)" },
            { "sig": "ptc.layout_solve(constraints: { table }, iterations?: number) -> table", "mode": "scene_write", "desc": "Run declarative spatial layout solver honoring human locks" },
            { "sig": "ptc.set_camera(patch: table) -> boolean", "mode": "scene_write", "desc": "Update OrbitCamera fields via CameraPatch" },
            { "sig": "ptc.set_render_settings(patch: table) -> boolean", "mode": "scene_write", "desc": "Patch RenderSettings via RenderSettingsPatch" },
            { "sig": "ptc.log(msg: string)", "mode": "read", "desc": "Append structured trace message returned in PTC logs" }
        ],
        "minimal_example": "local ids = {}\nfor i = 0, 3 do\n  local id = ptc.spawn({\n    name = 'Pillar_' .. i,\n    transform = { pos = { i * 3.0, 0.0, 0.0 }, rot_deg = {0,0,0}, scale = {1,1,1} },\n    components = { point_light = { intensity = 2.0, radius = 6.0 } }\n  })\n  table.insert(ids, id)\nend\nlocal rep = ptc.verify('fast')\nreturn { spawned = ids, score = rep.score, passed = rep.passed }"
    })
}

/// Classify any live JSON-RPC method into its `ToolAccessMode` (Fail-Closed: unknown methods default to `Admin`).
pub fn classify_rpc_access_mode(method: &str) -> ToolAccessMode {
    match method {
        "rpc.discover"
        | "rpc.openrpc"
        | "engine.query"
        | "engine.render_shot"
        | "engine.render_turn"
        | "engine.render_passes"
        | "engine.render_record_status"
        | "engine.render_stats"
        | "engine.physics_stats"
        | "engine.nav_find_path"
        | "engine.char_state"
        | "engine.trigger_inspect"
        | "engine.audio_inspect"
        | "engine.input_inspect"
        | "engine.log_summary"
        | "engine.log_query"
        | "engine.log_context"
        | "engine.log_assert"
        | "engine.debug_profile"
        | "engine.debug_bundle"
        | "engine.spline_inspect"
        | "engine.spline_sample"
        | "engine.spline_closest_point"
        | "engine.vfx_inspect"
        | "engine.contact_inspect"
        | "engine.wind_inspect"
        | "engine.wind_sample"
        | "engine.cam_list"
        | "engine.seq_inspect"
        | "engine.seq_validate"
        | "engine.ui_inspect"
        | "engine.script_check"
        | "engine.script_logs"
        | "engine.state_graph"
        | "engine.verify_scene"
        | "engine.scene_validate"
        | "engine.inspect_entity_sheet"
        | "engine.inspect_id_map"
        | "engine.inspect_health"
        | "engine.tool_search"
        | "engine.tool_describe"
        | "engine.harness_monitor"
        | "engine.harness_focus_entity"
        | "engine.harness_workflow" => ToolAccessMode::Read,

        "engine.exec"
        | "engine.batch"
        | "engine.layout_solve"
        | "engine.camera_set"
        | "engine.style_set"
        | "engine.paint_stroke"
        | "engine.paint_decal"
        | "engine.paint_clear"
        | "engine.sprite_extrude"
        | "engine.nav_bake"
        | "engine.nav_set_goal"
        | "engine.char_move"
        | "engine.audio_post_event"
        | "engine.audio_stop_all"
        | "engine.audio_set_rtpc"
        | "engine.audio_set_switch"
        | "engine.audio_set_state"
        | "engine.audio_bus_set"
        | "engine.input"
        | "engine.input_context"
        | "engine.input_gamepad"
        | "engine.input_replay"
        | "engine.log_mark"
        | "engine.debug_draw"
        | "engine.vfx_spawn"
        | "engine.contact_emit"
        | "engine.wind_impulse"
        | "engine.cam_set_active"
        | "engine.cam_blend"
        | "engine.seq_play"
        | "engine.seq_pause"
        | "engine.seq_stop"
        | "engine.seq_scrub"
        | "engine.ui_click"
        | "engine.ui_set_text"
        | "engine.prefab_instantiate" => ToolAccessMode::SceneWrite,

        "engine.ptc_run" | "engine.script_run" | "engine.script_reload" => {
            ToolAccessMode::ScriptExec
        }

        "engine.scene_save"
        | "engine.scene_load"
        | "engine.scene_new"
        | "engine.prefab_create"
        | "engine.asset_export"
        | "engine.asset_import"
        | "engine.terrain_export_heightmap"
        | "engine.chem_export_heatmap"
        | "engine.audio_bounce_wav"
        | "engine.render_record_start"
        | "engine.render_record_stop"
        | "engine.render_record_clip"
        | "engine.debug_trace_export"
        | "engine.vfx_reload"
        | "engine.input_rebind" => ToolAccessMode::AssetWrite,

        _ => ToolAccessMode::Admin,
    }
}

/// Real JSON Schema for OpenRPC 1.3.2 method parameters (eliminates opaque `{ "type": "object" }`).
pub fn rpc_params_schema_for_method(method: &str) -> Value {
    match method {
        "engine.exec" => serde_json::to_value(schema_for!(EngineCommand)).unwrap_or_else(|_| json!({"type": "object"})),
        "engine.query" => serde_json::to_value(schema_for!(EngineQuery)).unwrap_or_else(|_| json!({"type": "object"})),
        "engine.camera_set" => serde_json::to_value(schema_for!(CameraPatch)).unwrap_or_else(|_| json!({"type": "object"})),
        "engine.style_set" => serde_json::to_value(schema_for!(RenderSettingsPatch)).unwrap_or_else(|_| json!({"type": "object"})),
        "engine.verify_scene" => serde_json::to_value(schema_for!(VerificationConfig)).unwrap_or_else(|_| json!({"type": "object"})),
        "engine.batch" => json!({
            "type": "object",
            "required": ["commands"],
            "properties": {
                "label": { "type": "string" },
                "commands": { "type": "array", "items": serde_json::to_value(schema_for!(EngineCommand)).unwrap_or_else(|_| json!({"type": "object"})) },
                "dry_run": { "type": "boolean", "default": false }
            }
        }),
        "engine.layout_solve" => json!({
            "type": "object",
            "required": ["constraints"],
            "properties": {
                "constraints": { "type": "array", "items": serde_json::to_value(schema_for!(SpatialConstraint)).unwrap_or_else(|_| json!({"type": "object"})) },
                "locked_entities": { "type": "array", "items": { "type": "integer" } },
                "iterations": { "type": "integer", "default": 8 }
            }
        }),
        "engine.ptc_run" => json!({
            "type": "object",
            "required": ["script"],
            "properties": {
                "script": { "type": "string" },
                "dry_run": { "type": "boolean", "default": false },
                "max_spawns": { "type": "integer", "default": 256 }
            }
        }),
        "engine.tool_search" => json!({
            "type": "object",
            "properties": {
                "query": { "type": "string" },
                "domain": { "type": "string" },
                "limit": { "type": "integer", "default": 12 }
            }
        }),
        "engine.tool_describe" => json!({
            "type": "object",
            "required": ["kind", "name"],
            "properties": {
                "kind": { "type": "string", "enum": ["component", "tool", "command", "rpc", "constraint", "ptc", "schema"] },
                "name": { "type": "string" }
            }
        }),
        "engine.harness_monitor" => json!({
            "type": "object",
            "properties": {
                "limit": { "type": "integer", "default": 50 },
                "set_scope": { "type": "string", "enum": ["read_only", "scene_author", "script_author", "full_control"] }
            }
        }),
        "engine.harness_set_scope" => json!({
            "type": "object",
            "required": ["scope"],
            "properties": {
                "scope": { "type": "string", "enum": ["read_only", "scene_author", "script_author", "full_control"] },
                "reason": { "type": "string" }
            }
        }),
        "engine.harness_focus_entity" => json!({
            "type": "object",
            "required": ["entity_id"],
            "properties": {
                "entity_id": { "type": "integer" },
                "frame_camera": { "type": "boolean", "default": true }
            }
        }),
        "engine.harness_workflow" => json!({
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": { "type": "string", "enum": ["list_templates", "status", "init", "add_requirement", "attach_artifact", "approve_node", "advance", "rework", "override", "move_card", "export_template"] },
                "template": { "type": "string" },
                "goal": { "type": "string" },
                "run_id": { "type": "string" },
                "node": { "type": "string" },
                "kind": { "type": "string" },
                "title": { "type": "string" },
                "path": { "type": "string" },
                "text": { "type": "string" },
                "reason": { "type": "string" },
                "approved": { "type": "boolean" },
                "capture_viewport": { "type": "boolean" },
                "pos": { "type": "array", "items": { "type": "number" } }
            }
        }),
        "engine.scene_validate" | "engine.state_graph" | "rpc.discover" | "rpc.openrpc" => {
            json!({ "type": "object", "properties": {} })
        }
        "engine.scene_save" | "engine.scene_load" => json!({
            "type": "object",
            "required": ["path"],
            "properties": { "path": { "type": "string" } }
        }),
        "engine.inspect_entity_sheet" => json!({
            "type": "object",
            "required": ["entity", "out"],
            "properties": {
                "entity": { "type": "string" },
                "out": { "type": "string" },
                "tile_w": { "type": "integer", "default": 320 },
                "tile_h": { "type": "integer", "default": 240 },
                "isolate": { "type": "boolean", "default": false }
            }
        }),
        "engine.inspect_id_map" => json!({
            "type": "object",
            "required": ["out"],
            "properties": {
                "out": { "type": "string" },
                "width": { "type": "integer", "default": 640 },
                "height": { "type": "integer", "default": 360 }
            }
        }),
        "engine.inspect_health" => json!({
            "type": "object",
            "properties": {
                "width": { "type": "integer", "default": 480 },
                "height": { "type": "integer", "default": 270 }
            }
        }),
        _ => json!({ "type": "object" }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_scope_enforces_access_modes_and_never_escalates() {
        assert!(CapabilityScope::ReadOnly.allows(ToolAccessMode::Read));
        assert!(!CapabilityScope::ReadOnly.allows(ToolAccessMode::SceneWrite));
        assert!(!CapabilityScope::SceneAuthor.allows(ToolAccessMode::ScriptExec));
        assert!(CapabilityScope::ScriptAuthor.allows(ToolAccessMode::ScriptExec));
        assert!(!CapabilityScope::ScriptAuthor.allows(ToolAccessMode::AssetWrite));
        assert!(CapabilityScope::FullControl.allows(ToolAccessMode::Admin));

        assert_eq!(
            CapabilityScope::ReadOnly.intersect(CapabilityScope::FullControl),
            CapabilityScope::ReadOnly
        );
        assert_eq!(
            CapabilityScope::FullControl.intersect(CapabilityScope::SceneAuthor),
            CapabilityScope::SceneAuthor
        );
    }

    #[test]
    fn tool_registry_describe_and_search_work_with_self_healing_suggestions() {
        let reg = ToolRegistry::builtin();
        assert!(reg.names().len() >= 18);

        let desc = reg.describe("component", "point_light").expect("point_light schema");
        assert_eq!(desc["type_id"], "point_light");
        assert!(desc["minimal_example"].is_object());

        let err = reg.describe("component", "point_ligh").expect_err("typo must fail");
        assert_eq!(err.code, "UNKNOWN_COMPONENT");
        assert!(err.did_you_mean.contains(&"point_light".to_string()));

        let ptc = reg.describe("ptc", "splax_ptc_luau").expect("ptc doc");
        assert_eq!(ptc["global_table"], "ptc");

        let found = reg.search("ptc", None, 10);
        assert!(!found["tools"].as_array().unwrap().is_empty());
    }
}
