//! Unified SplaX Toolset Registry (SSOT), Effect Access Modes & Capability Scopes.
//!
//! Combines UE 5.9's reflection-driven `ToolsetRegistry` (`ToolAccessMode`),
//! UE 6.0 / Verse's explicit effect discipline, and DeepSeek Harness / Anthropic's
//! Progressive Disclosure (`splax_tool_search` + `splax_describe`) so external Agents
//! never suffer from 2,000-tool context bloat or opaque `{ "type": "object" }` schemas.

use crate::command::{CameraPatch, EngineCommand, EngineQuery, RenderSettingsPatch};
use engine_ecs::components::{EntityId, Tags};
use engine_ecs::registry::global_component_registry;
use engine_ecs::validation::{AgentDiagnostic, ValidationMode, suggest_closest};
use engine_ecs::world::{EntityBlueprint, EntityPatch, GameWorld};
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

/// Canonical tag attached to temporary 18% Grey / Chrome Lookdev calibration probe spheres.
pub const LOOKDEV_PROBE_TAG: &str = "splax_lookdev_probe";

/// Registered ECS component type IDs exclusively belonging to the Lighting Department.
pub const LIGHTING_COMPONENT_KEYS: &[&str] = &[
    "directional_light",
    "point_light",
    "spot_light",
    "rect_light",
    "sky_light",
];

/// Returns true if `key` is a registered Light component key.
pub fn is_lighting_allowed_component(key: &str) -> bool {
    LIGHTING_COMPONENT_KEYS.contains(&key)
}

/// Returns true if `bp` is a pure Lighting entity (or a tagged Lookdev calibration probe sphere)
/// permitted to be spawned/edited under `CapabilityScope::LightingAuthor`.
pub fn is_lighting_entity_blueprint(bp: &EntityBlueprint) -> bool {
    let is_probe = bp.tags.iter().any(|t| t == LOOKDEV_PROBE_TAG);
    if is_probe {
        return bp
            .components
            .keys()
            .all(|k| k == "sdf" || k == "material" || is_lighting_allowed_component(k));
    }
    if bp.components.is_empty() {
        // Allow empty light-rig group folder/root entities (e.g. `LGT_MasterRig`)
        return bp.name.starts_with("LGT_") || bp.tags.iter().any(|t| t == "light_rig");
    }
    bp.components.keys().all(|k| is_lighting_allowed_component(k))
}

/// Returns true if an existing ECS entity is a Lighting entity or Lookdev calibration probe.
pub fn is_lighting_entity_in_world(world: &GameWorld, id: EntityId) -> bool {
    let Some(bp) = world.export_blueprint(id) else {
        return false;
    };
    is_lighting_entity_blueprint(&bp)
}

/// Returns true if an entity carries the temporary Lookdev calibration probe tag.
pub fn is_lookdev_probe_in_world(world: &GameWorld, id: EntityId) -> bool {
    world
        .hecs_entity(id)
        .and_then(|e| {
            world
                .ecs
                .get::<&Tags>(e)
                .ok()
                .map(|t| t.0.iter().any(|tag| tag == LOOKDEV_PROBE_TAG))
        })
        .unwrap_or(false)
}

/// Validate a single `EngineCommand` against `CapabilityScope::LightingAuthor` department rules:
/// protects all modeled geometry while permitting Lights, Lookdev calibration probes, RenderSettings,
/// Camera, and Checkpoint/Undo/Redo.
pub fn check_command_allowed_in_lighting_scope(
    world: &GameWorld,
    cmd: &EngineCommand,
    path: &str,
) -> Result<(), AgentDiagnostic> {
    let deny = |detail: String| -> AgentDiagnostic {
        AgentDiagnostic::new(
            "LIGHTING_SCOPE_GEOMETRY_PROTECTED",
            path,
            detail,
            Vec::new(),
            "Active CapabilityScope is LightingAuthor (geometry protected). Only Light entities (directional/point/spot/rect/sky_light), tagged Lookdev probes (`splax_lookdev_probe`), RenderSettings, Camera, and Checkpoints may be modified.",
        )
    };
    match cmd {
        EngineCommand::SetRenderSettings { .. }
        | EngineCommand::SetCamera { .. }
        | EngineCommand::SetCameraPreset { .. }
        | EngineCommand::FrameCamera
        | EngineCommand::Checkpoint { .. }
        | EngineCommand::Rollback { .. }
        | EngineCommand::Undo { .. }
        | EngineCommand::Redo { .. } => Ok(()),

        EngineCommand::SpawnEntity { blueprint } => {
            if is_lighting_entity_blueprint(blueprint) {
                Ok(())
            } else {
                Err(deny(format!(
                    "Cannot spawn non-lighting entity '{}' under LightingAuthor scope.",
                    blueprint.name
                )))
            }
        }
        EngineCommand::PatchEntity { id, patch } => {
            if !is_lighting_entity_in_world(world, *id) {
                return Err(deny(format!(
                    "Cannot patch non-lighting geometry entity #{} under LightingAuthor scope.",
                    id.0
                )));
            }
            let is_probe = is_lookdev_probe_in_world(world, *id);
            for key in patch.components.keys() {
                let ok = is_lighting_allowed_component(key)
                    || (is_probe && (key == "sdf" || key == "material"));
                if !ok {
                    return Err(deny(format!(
                        "Cannot attach non-lighting component '{key}' to entity #{} under LightingAuthor scope.",
                        id.0
                    )));
                }
            }
            Ok(())
        }
        EngineCommand::DeleteEntity { id } => {
            if is_lighting_entity_in_world(world, *id) {
                Ok(())
            } else {
                Err(deny(format!(
                    "Cannot delete non-lighting geometry entity #{} under LightingAuthor scope.",
                    id.0
                )))
            }
        }
        EngineCommand::SelectPalette { .. } | EngineCommand::SetPaletteSwatch { .. } => Ok(()),
        _ => Err(deny(format!(
            "Command {:?} is not permitted under LightingAuthor scope (only lighting entities, Lookdev probes, RenderSettings, Camera, and Checkpoints are allowed).",
            cmd.access_mode()
        ))),
    }
}

/// Validate a `RenderSettingsPatch` against `CapabilityScope::GradingAuthor` department rules:
/// only color management (`color`), post-process (`post`), and debug view/config (`debug_view`, `debug_config`)
/// are permitted — sun, ambient, lighting, fog, volumetrics, and stylization geometry params are blocked.
pub fn check_render_settings_patch_allowed_in_grading_scope(
    patch: &RenderSettingsPatch,
    path: &str,
) -> Result<(), AgentDiagnostic> {
    let mut forbidden: Vec<&'static str> = Vec::new();
    if patch.style_preset.is_some() { forbidden.push("style_preset"); }
    if patch.pipeline_mode.is_some() { forbidden.push("pipeline_mode"); }
    if patch.pixel_scale.is_some() { forbidden.push("pixel_scale"); }
    if patch.sort_mode.is_some() { forbidden.push("sort_mode"); }
    if patch.stochastic_alpha.is_some() { forbidden.push("stochastic_alpha"); }
    if patch.use_compact_32b_static.is_some() { forbidden.push("use_compact_32b_static"); }
    if patch.splat_scale.is_some() { forbidden.push("splat_scale"); }
    if patch.footprint_override.is_some() { forbidden.push("footprint_override"); }
    if patch.footprint_softness.is_some() { forbidden.push("footprint_softness"); }
    if patch.bayer_alpha_dither.is_some() { forbidden.push("bayer_alpha_dither"); }
    if patch.use_color_ramps.is_some() { forbidden.push("use_color_ramps"); }
    if patch.dither_mode.is_some() { forbidden.push("dither_mode"); }
    if patch.dither_strength.is_some() { forbidden.push("dither_strength"); }
    if patch.outline_enabled.is_some() { forbidden.push("outline_enabled"); }
    if patch.outline_depth_thresh.is_some() { forbidden.push("outline_depth_thresh"); }
    if patch.outline_normal_thresh.is_some() { forbidden.push("outline_normal_thresh"); }
    if patch.outline_color_srgb.is_some() { forbidden.push("outline_color_srgb"); }
    if patch.edge_supersample.is_some() { forbidden.push("edge_supersample"); }
    if patch.sun_azimuth_deg.is_some() { forbidden.push("sun_azimuth_deg"); }
    if patch.sun_elevation_deg.is_some() { forbidden.push("sun_elevation_deg"); }
    if patch.sun_color_srgb.is_some() { forbidden.push("sun_color_srgb"); }
    if patch.sun_intensity.is_some() { forbidden.push("sun_intensity"); }
    if patch.relight_strength.is_some() { forbidden.push("relight_strength"); }
    if patch.ambient_strength.is_some() { forbidden.push("ambient_strength"); }
    if patch.background_srgb.is_some() { forbidden.push("background_srgb"); }
    if patch.animate.is_some() { forbidden.push("animate"); }
    if patch.anim_speed.is_some() { forbidden.push("anim_speed"); }
    if patch.lighting.is_some() { forbidden.push("lighting"); }
    if patch.volume.is_some() { forbidden.push("volume"); }
    if patch.volumetric_fog.is_some() { forbidden.push("volumetric_fog"); }
    if patch.painterly.is_some() { forbidden.push("painterly"); }
    if patch.glyph_ascii.is_some() { forbidden.push("glyph_ascii"); }
    if patch.sh_max_degree.is_some() { forbidden.push("sh_max_degree"); }
    if patch.sh_strength.is_some() { forbidden.push("sh_strength"); }

    if forbidden.is_empty() {
        Ok(())
    } else {
        Err(AgentDiagnostic::new(
            "GRADING_SCOPE_ONLY_COLOR_AND_POST",
            path,
            format!(
                "Cannot modify non-grading RenderSettings field(s) [{}] under GradingAuthor scope.",
                forbidden.join(", ")
            ),
            vec!["color".into(), "post".into(), "debug_view".into(), "debug_config".into()],
            "Active CapabilityScope is GradingAuthor (geometry & 3D lights locked). Only `color` (ColorManagementSettings), `post` (PostProcessSettings), `debug_view`, `debug_config`, Camera, and Checkpoints may be modified.",
        ))
    }
}

/// Validate a single `EngineCommand` against `CapabilityScope::GradingAuthor` (DI Colorist) rules:
/// locks BOTH modeled geometry AND all 3D light entities; permits ONLY `color`/`post`/`debug_view`/`debug_config`
/// in `SetRenderSettings`, Camera navigation, and Checkpoint/Rollback/Undo/Redo.
pub fn check_command_allowed_in_grading_scope(
    cmd: &EngineCommand,
    path: &str,
) -> Result<(), AgentDiagnostic> {
    match cmd {
        EngineCommand::SetRenderSettings { patch } => {
            check_render_settings_patch_allowed_in_grading_scope(patch, path)
        }
        EngineCommand::SetCamera { .. }
        | EngineCommand::SetCameraPreset { .. }
        | EngineCommand::FrameCamera
        | EngineCommand::Checkpoint { .. }
        | EngineCommand::Rollback { .. }
        | EngineCommand::Undo { .. }
        | EngineCommand::Redo { .. } => Ok(()),
        _ => Err(AgentDiagnostic::new(
            "GRADING_SCOPE_ONLY_COLOR_AND_POST",
            path,
            format!(
                "Command {:?} is blocked under GradingAuthor scope (geometry AND 3D lights are strictly locked in DI grading).",
                cmd.access_mode()
            ),
            Vec::new(),
            "Active CapabilityScope is GradingAuthor (Color/Post Only). Use SetRenderSettings with only `color` / `post`, or switch to LightingAuthor/SceneAuthor if lights or geometry must change.",
        )),
    }
}

/// Session-level capability fence enforced inside `CommandBus` & `EngineHost::handle_rpc`
/// (prevents local control-plane privilege escalation / CVE-2026-82533 class bypasses).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CapabilityScope {
    /// Strictly read-only: blocks all scene/script/asset mutations (also serves as Studio Emergency Freeze).
    ReadOnly,
    /// Film DI Color Grading Department fence: locks BOTH geometry AND 3D lights; permits ONLY
    /// `ColorManagementSettings` (`color`), `PostProcessSettings` (`post`), Camera, and Checkpoints!
    GradingAuthor,
    /// Film/Game Lighting Department fence: allows Lights, Lookdev calibration probes, RenderSettings
    /// (Exposure/Grading/Fog/GI/Bloom), Camera & Checkpoints while strictly protecting modeled geometry!
    LightingAuthor,
    /// Allows read + scene authoring (spawn/patch/delete/layout/checkpoint/rollback), blocks script exec & disk writes.
    SceneAuthor,
    /// Allows read + scene authoring + sandboxed Luau PTC & script execution/testing.
    ScriptAuthor,
    /// Full authoring & persistence access (still honors human entity locks unless explicitly overridden).
    #[default]
    FullControl,
}

impl CapabilityScope {
    pub const ALL: [CapabilityScope; 6] = [
        Self::ReadOnly,
        Self::GradingAuthor,
        Self::LightingAuthor,
        Self::SceneAuthor,
        Self::ScriptAuthor,
        Self::FullControl,
    ];

    pub fn allows(self, mode: ToolAccessMode) -> bool {
        match self {
            Self::ReadOnly => matches!(mode, ToolAccessMode::Read),
            Self::GradingAuthor => matches!(mode, ToolAccessMode::Read | ToolAccessMode::SceneWrite),
            Self::LightingAuthor => matches!(mode, ToolAccessMode::Read | ToolAccessMode::SceneWrite),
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
            Self::GradingAuthor => "GradingAuthor (Color/Post Only)",
            Self::LightingAuthor => "LightingAuthor (Geom Locked)",
            Self::SceneAuthor => "SceneAuthor",
            Self::ScriptAuthor => "ScriptAuthor (+PTC)",
            Self::FullControl => "FullControl",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::GradingAuthor => "grading_author",
            Self::LightingAuthor => "lighting_author",
            Self::SceneAuthor => "scene_author",
            Self::ScriptAuthor => "script_author",
            Self::FullControl => "full_control",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "read_only" | "readonly" | "read" | "freeze" => Some(Self::ReadOnly),
            "grading_author" | "grading" | "colorist" | "di" => Some(Self::GradingAuthor),
            "lighting_author" | "lighting" | "light" => Some(Self::LightingAuthor),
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

        // ── Film + Game Cinematic Lighting & Lookdev Tools ────────────────
        reg.register(ToolDescriptor {
            name: "splax_lighting_audit".into(),
            domain: "lighting".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Run style-agnostic Film+Game Lighting QC: NaN/dead-frame safety, Light/Shadow/LightComplexity performance budget, 18% Grey Ball Key-to-Fill calibration, Hero-background readability, and Color Script statistical drift advisory.".into(),
            rpc_method: Some("engine.lighting_audit".into()),
            cli_hint: Some("splax lighting audit --hero HeroStoneArch".into()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "hero_entities": { "type": "array", "items": { "type": "string" } },
                    "color_script_path": { "type": "string" },
                    "max_enabled_lights": { "type": "integer", "default": 32 },
                    "max_shadow_casters": { "type": "integer", "default": 6 },
                    "require_lookdev_removed": { "type": "boolean", "default": false }
                }
            }),
            minimal_example: json!({ "hero_entities": ["HeroStoneArch"], "max_shadow_casters": 6 }),
        });

        reg.register(ToolDescriptor {
            name: "splax_lighting_lookdev_rig".into(),
            domain: "lighting".into(),
            access_mode: ToolAccessMode::SceneWrite,
            summary: "Spawn, remove, or inspect the temporary Lookdev Calibration Rig (18% Matte Grey Ball + Mirror Chrome Ball tagged `splax_lookdev_probe`).".into(),
            rpc_method: Some("engine.lighting_lookdev_rig".into()),
            cli_hint: Some("splax lighting lookdev-rig spawn".into()),
            input_schema: json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["spawn", "remove", "status"] },
                    "target_entity": { "type": "string", "description": "Optional hero entity name/id to place spheres near" },
                    "radius": { "type": "number", "default": 0.32 }
                }
            }),
            minimal_example: json!({ "action": "spawn", "radius": 0.32 }),
        });

        reg.register(ToolDescriptor {
            name: "splax_lighting_rig_preset".into(),
            domain: "lighting".into(),
            access_mode: ToolAccessMode::SceneWrite,
            summary: "Save, apply, or list reusable Master Light Rig presets (`.splax/memory/light_rigs/<id>.lightrig.json`) containing all lights + Exposure/Grading/Fog/GI RenderSettings without modifying scene geometry.".into(),
            rpc_method: Some("engine.lighting_rig_preset".into()),
            cli_hint: Some("splax lighting rig save --id courtyard_dusk --name \"Courtyard Dusk Master\"".into()),
            input_schema: json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["save", "apply", "list"] },
                    "id": { "type": "string" },
                    "name": { "type": "string" },
                    "description": { "type": "string" },
                    "tags": { "type": "array", "items": { "type": "string" } }
                }
            }),
            minimal_example: json!({ "action": "save", "id": "courtyard_master", "name": "Courtyard Master Rig" }),
        });

        reg.register(ToolDescriptor {
            name: "splax_render_debug_sheet".into(),
            domain: "lighting".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Render a 3x3 AOV diagnostic contact sheet (`lighting` incl. FalseColorExposure & LightComplexity, `gi`, or `material`) to PNG.".into(),
            rpc_method: Some("engine.render_debug_sheet".into()),
            cli_hint: Some("splax render debug-sheet --preset lighting --out lighting_aov.png".into()),
            input_schema: json!({
                "type": "object",
                "required": ["out"],
                "properties": {
                    "preset": { "type": "string", "enum": ["lighting", "gi", "material"], "default": "lighting" },
                    "out": { "type": "string" },
                    "tile_w": { "type": "integer", "default": 320 },
                    "tile_h": { "type": "integer", "default": 180 }
                }
            }),
            minimal_example: json!({ "preset": "lighting", "out": "lighting_aov_sheet.png" }),
        });

        // ── Film DI Color Grading & Video Scopes Tools (Phase 4) ──
        reg.register(ToolDescriptor {
            name: "splax_color_scopes".into(),
            domain: "color_grading".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Render a 2x2 broadcast/DI Video Scopes PNG (Luma Waveform 0-100 IRE, RGB Parade, Vectorscope with Skin-Tone I-Line & Rec.709 targets, RGB+Luma Histogram) plus exact numeric telemetry.".into(),
            rpc_method: Some("engine.color_scopes".into()),
            cli_hint: Some("splax color scopes --out scopes.png".into()),
            input_schema: json!({
                "type": "object",
                "required": ["out"],
                "properties": {
                    "out": { "type": "string", "description": "Output PNG path for the 2x2 Video Scopes sheet." },
                    "width": { "type": "integer", "default": 640 },
                    "height": { "type": "integer", "default": 360 }
                }
            }),
            minimal_example: json!({ "out": "color_scopes.png", "width": 640, "height": 360 }),
        });

        reg.register(ToolDescriptor {
            name: "splax_color_grading_audit".into(),
            domain: "color_grading".into(),
            access_mode: ToolAccessMode::Read,
            summary: "Run style-agnostic DI Color Grading QC (NaN/Inf invariant, single-channel gamut clipping, dynamic-range collapse, RGB Parade shadow/mid/highlight balance, Vectorscope saturation, optional reference still drift).".into(),
            rpc_method: Some("engine.color_grading_audit".into()),
            cli_hint: Some("splax color audit [--ref-still ref.png]".into()),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "ref_still_path": { "type": "string", "description": "Optional reference movie still PNG for advisory 3-band drift telemetry." },
                    "max_channel_clip_pct": { "type": "number", "default": 18.0 },
                    "min_dynamic_range_span": { "type": "number", "default": 0.08 },
                    "width": { "type": "integer", "default": 480 },
                    "height": { "type": "integer", "default": 270 }
                }
            }),
            minimal_example: json!({ "max_channel_clip_pct": 18.0 }),
        });

        reg.register(ToolDescriptor {
            name: "splax_color_lut".into(),
            domain: "color_grading".into(),
            access_mode: ToolAccessMode::SceneWrite,
            summary: "Bidirectional Iridas/DaVinci .cube 3D LUT tool: import a .cube file directly into the GPU 32^3 combine_lut baker (0ms per-pixel cost), clear active LUT, export current grade as a 33^3 .cube LUT, or inspect .cube metadata.".into(),
            rpc_method: Some("engine.color_lut".into()),
            cli_hint: Some("splax color lut import|clear|export|inspect".into()),
            input_schema: json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["import", "clear", "export", "inspect"] },
                    "path": { "type": "string", "description": "Input/output .cube file path or res:// URI." },
                    "intensity": { "type": "number", "default": 1.0 },
                    "domain": { "type": "string", "enum": ["srgb_display", "linear_working"], "default": "srgb_display" },
                    "title": { "type": "string" }
                }
            }),
            minimal_example: json!({ "action": "export", "path": "show_grade_33.cube", "title": "ShowMasterGrade" }),
        });

        reg.register(ToolDescriptor {
            name: "splax_color_look_preset".into(),
            domain: "color_grading".into(),
            access_mode: ToolAccessMode::SceneWrite,
            summary: "Save, list, or apply portable Show Look grading presets (.splax/memory/color_looks/<id>.look.json) across shots without touching geometry or 3D lights.".into(),
            rpc_method: Some("engine.color_look_preset".into()),
            cli_hint: Some("splax color look save|apply|list".into()),
            input_schema: json!({
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": { "type": "string", "enum": ["save", "apply", "list"] },
                    "id": { "type": "string" },
                    "name": { "type": "string" },
                    "description": { "type": "string" },
                    "include_optical_finishing": { "type": "boolean", "default": true },
                    "tags": { "type": "array", "items": { "type": "string" } }
                }
            }),
            minimal_example: json!({ "action": "save", "id": "act1_master_look", "name": "Act 1 Master Look" }),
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
        | "engine.harness_workflow"
        | "engine.render_debug_sheet"
        | "engine.lighting_audit"
        | "engine.color_scopes"
        | "engine.color_grading_audit" => ToolAccessMode::Read,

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
        | "engine.prefab_instantiate"
        | "engine.lighting_lookdev_rig"
        | "engine.lighting_rig_preset"
        | "engine.color_lut"
        | "engine.color_look_preset" => ToolAccessMode::SceneWrite,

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
                "scope": { "type": "string", "enum": ["read_only", "grading_author", "lighting_author", "scene_author", "script_author", "full_control"] },
                "reason": { "type": "string" }
            }
        }),
        "engine.color_scopes" => json!({
            "type": "object",
            "required": ["out"],
            "properties": {
                "out": { "type": "string" },
                "width": { "type": "integer", "default": 640 },
                "height": { "type": "integer", "default": 360 }
            }
        }),
        "engine.color_grading_audit" => json!({
            "type": "object",
            "properties": {
                "ref_still_path": { "type": "string" },
                "max_channel_clip_pct": { "type": "number", "default": 18.0 },
                "min_dynamic_range_span": { "type": "number", "default": 0.08 },
                "width": { "type": "integer", "default": 480 },
                "height": { "type": "integer", "default": 270 }
            }
        }),
        "engine.color_lut" => json!({
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": { "type": "string", "enum": ["import", "clear", "export", "inspect"] },
                "path": { "type": "string" },
                "intensity": { "type": "number", "default": 1.0 },
                "domain": { "type": "string", "enum": ["srgb_display", "linear_working"], "default": "srgb_display" },
                "title": { "type": "string" }
            }
        }),
        "engine.color_look_preset" => json!({
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": { "type": "string", "enum": ["save", "apply", "list"] },
                "id": { "type": "string" },
                "name": { "type": "string" },
                "description": { "type": "string" },
                "include_optical_finishing": { "type": "boolean", "default": true },
                "tags": { "type": "array", "items": { "type": "string" } }
            }
        }),
        "engine.render_debug_sheet" => json!({
            "type": "object",
            "required": ["out"],
            "properties": {
                "preset": { "type": "string", "enum": ["lighting", "gi", "material"], "default": "lighting" },
                "out": { "type": "string" },
                "tile_w": { "type": "integer", "default": 320 },
                "tile_h": { "type": "integer", "default": 180 }
            }
        }),
        "engine.lighting_lookdev_rig" => json!({
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": { "type": "string", "enum": ["spawn", "remove", "status"] },
                "target_entity": { "type": "string" },
                "radius": { "type": "number", "default": 0.32 }
            }
        }),
        "engine.lighting_audit" => json!({
            "type": "object",
            "properties": {
                "hero_entities": { "type": "array", "items": { "type": "string" } },
                "color_script_path": { "type": "string" },
                "max_enabled_lights": { "type": "integer", "default": 32 },
                "max_shadow_casters": { "type": "integer", "default": 6 },
                "require_lookdev_removed": { "type": "boolean", "default": false }
            }
        }),
        "engine.lighting_rig_preset" => json!({
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": { "type": "string", "enum": ["save", "apply", "list"] },
                "id": { "type": "string" },
                "name": { "type": "string" },
                "description": { "type": "string" },
                "tags": { "type": "array", "items": { "type": "string" } }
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
                "action": { "type": "string", "enum": ["list_templates", "status", "init", "add_requirement", "attach_artifact", "approve_node", "advance", "skip_optional", "rework", "override", "move_card", "add_tool_card", "remove_tool_card", "export_template", "lock_lighting_baseline", "init_grading_baseline"] },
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
        assert_eq!(reg.names().len(), 33, "expected 33 SSOT tools including 4 color grading tools");
    }

    #[test]
    fn grading_author_scope_locks_geometry_and_lights_and_only_permits_color_and_post() {
        use crate::bus::{CommandBus, EngineState};
        use crate::command::{CommandSource, EngineCommand, RenderSettingsPatch};
        use engine_render_config::render_settings::{ColorManagementSettings, PostProcessSettings, TonemapperKind};
        use engine_ecs::world::EntityBlueprint;
        use std::collections::BTreeMap;

        let mut state = EngineState::new_default();
        let mut bus = CommandBus::default();
        let grading_policy = ExecutionPolicy {
            scope: CapabilityScope::GradingAuthor,
            ..ExecutionPolicy::default()
        };

        // 1. Spawning a 3D light entity MUST be rejected under GradingAuthor!
        let mut light_comps = BTreeMap::new();
        light_comps.insert("point_light".to_string(), json!({ "intensity": 6.0, "radius": 8.0 }));
        let err_light = bus
            .execute_with_policy(
                &mut state,
                CommandSource::Agent,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "LGT_BlockedInDI".into(),
                        components: light_comps,
                        ..Default::default()
                    },
                },
                None,
                &grading_policy,
            )
            .expect_err("GradingAuthor must block spawning 3D lights");
        assert!(err_light.contains("GRADING_SCOPE_ONLY_COLOR_AND_POST"));

        // 2. Patching non-grading RenderSettings fields (e.g. sun_intensity) MUST be rejected!
        let err_sun = bus
            .execute_with_policy(
                &mut state,
                CommandSource::Agent,
                EngineCommand::SetRenderSettings {
                    patch: RenderSettingsPatch {
                        sun_intensity: Some(12.0),
                        ..RenderSettingsPatch::default()
                    },
                },
                None,
                &grading_policy,
            )
            .expect_err("GradingAuthor must block modifying sun_intensity");
        assert!(err_sun.contains("GRADING_SCOPE_ONLY_COLOR_AND_POST"));
        assert!(err_sun.contains("sun_intensity"));

        // 3. Patching color + post MUST succeed!
        let mut color = ColorManagementSettings::default();
        color.tonemapper = TonemapperKind::AcesFilmic;
        let mut post = PostProcessSettings::default();
        post.vignette_intensity = 0.25;
        bus.execute_with_policy(
            &mut state,
            CommandSource::Agent,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch {
                    color: Some(color),
                    post: Some(post),
                    ..RenderSettingsPatch::default()
                },
            },
            None,
            &grading_policy,
        )
        .expect("GradingAuthor must allow color + post patch");
        assert_eq!(state.settings.color.tonemapper, TonemapperKind::AcesFilmic);
        assert!((state.settings.post.vignette_intensity - 0.25).abs() < 1e-5);
    }

    #[test]
    fn lighting_author_scope_protects_geometry_and_permits_lights_and_lookdev_probes() {
        use crate::bus::{CommandBus, EngineState};
        use crate::command::{CommandSource, EngineCommand, RenderSettingsPatch};
        use engine_ecs::world::EntityBlueprint;
        use std::collections::BTreeMap;

        let mut state = EngineState::new_default();
        let mut bus = CommandBus::default();

        // Spawn a geometry entity under FullControl first
        let mut geom_comps = BTreeMap::new();
        geom_comps.insert("sdf".to_string(), json!({ "shape": { "Sphere": { "radius": 1.0 } } }));
        let geom_bp = EntityBlueprint {
            name: "HeroArch".into(),
            components: geom_comps,
            ..Default::default()
        };
        let (geom_rec, _) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SpawnEntity { blueprint: geom_bp.clone() },
                None,
            )
            .expect("spawn geometry");
        let geom_id = geom_rec.affected_entity.unwrap();

        let lighting_policy = ExecutionPolicy {
            scope: CapabilityScope::LightingAuthor,
            ..ExecutionPolicy::default()
        };

        // 1. Spawning, patching, or deleting non-light geometry MUST be rejected!
        let err_spawn = bus
            .execute_with_policy(
                &mut state,
                CommandSource::Agent,
                EngineCommand::SpawnEntity { blueprint: geom_bp },
                None,
                &lighting_policy,
            )
            .expect_err("LightingAuthor must block spawning geometry");
        assert!(err_spawn.contains("LIGHTING_SCOPE_GEOMETRY_PROTECTED"));

        let err_del = bus
            .execute_with_policy(
                &mut state,
                CommandSource::Agent,
                EngineCommand::DeleteEntity { id: geom_id },
                None,
                &lighting_policy,
            )
            .expect_err("LightingAuthor must block deleting geometry");
        assert!(err_del.contains("LIGHTING_SCOPE_GEOMETRY_PROTECTED"));

        // 2. Spawning a Light entity, a Lookdev probe sphere, and patching RenderSettings MUST succeed!
        let mut light_comps = BTreeMap::new();
        light_comps.insert("point_light".to_string(), json!({ "intensity": 6.0, "radius": 8.0 }));
        let (light_rec, _) = bus
            .execute_with_policy(
                &mut state,
                CommandSource::Agent,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "LGT_Key_Main".into(),
                        components: light_comps,
                        ..Default::default()
                    },
                },
                None,
                &lighting_policy,
            )
            .expect("LightingAuthor must permit spawning Light entity");
        let light_id = light_rec.affected_entity.unwrap();

        let mut probe_comps = BTreeMap::new();
        probe_comps.insert("sdf".to_string(), json!({ "shape": { "Sphere": { "radius": 0.32 } } }));
        let (probe_rec, _) = bus
            .execute_with_policy(
                &mut state,
                CommandSource::Agent,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "LGT_Lookdev_Grey18".into(),
                        tags: vec![LOOKDEV_PROBE_TAG.to_string()],
                        components: probe_comps,
                        ..Default::default()
                    },
                },
                None,
                &lighting_policy,
            )
            .expect("LightingAuthor must permit spawning Lookdev probe");
        let probe_id = probe_rec.affected_entity.unwrap();

        bus.execute_with_policy(
            &mut state,
            CommandSource::Agent,
            EngineCommand::SetRenderSettings {
                patch: RenderSettingsPatch::default(),
            },
            None,
            &lighting_policy,
        )
        .expect("LightingAuthor must permit SetRenderSettings");

        // Deleting our own Light and Lookdev probe MUST succeed
        bus.execute_with_policy(
            &mut state,
            CommandSource::Agent,
            EngineCommand::DeleteEntity { id: light_id },
            None,
            &lighting_policy,
        )
        .expect("LightingAuthor must permit deleting Light entity");
        bus.execute_with_policy(
            &mut state,
            CommandSource::Agent,
            EngineCommand::DeleteEntity { id: probe_id },
            None,
            &lighting_policy,
        )
        .expect("LightingAuthor must permit deleting Lookdev probe");
    }
}
