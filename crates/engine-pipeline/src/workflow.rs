//! Extensible Declarative Workflow Engine & Unreal-Canvas-Inspired 2D Spatial Graph.
//!
//! Pure Rust & WASM-compatible (`no wgpu`, `no winit`, `no egui`, `no ureq`).
//!
//! Supports:
//! - Built-in workflow templates (`modeling_strict`: Design -> Reference -> Modeling -> Verify -> Rework/Finalize;
//!   `gameplay_feature`: Design -> Implement -> Verify -> Rework/Finalize)
//! - Project-custom templates automatically discovered from `.splax/workflows/*.workflow.json`
//! - Strict stage capability gating (`WorkflowNodeDef::allowed_scope` intersected with EngineHost scope)
//! - Deterministic `VerificationGate` evaluation with automatic `OnFailRework` loop-back and `ReworkTicket` generation
//! - Human Director manual rework (e.g. return to Reference Image) and audited Admin Override (`reason` required)
//! - Persistent 2D Canvas card coordinates (`canvas_pos`, `card_size`) shared between Human UI and AI Agents

use engine_command::CapabilityScope;
use engine_scene::verifier::{VerificationReport, VerifyCheckKind, VerifySeverity};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn unix_now_secs() -> u64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
}

/// Visual & behavioral taxonomy of a node card on the Harness 2D Canvas (inspired by Unreal Canvas).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowNodeKind {
    /// Tool Card: Design specification, goal, style, bounds & executable contracts.
    DesignBrief,
    /// Tool/Action Card: Reference images, viewport captures, local/provider image generation & human approval.
    ReferenceBoard,
    /// Action Card: Active 3D modeling, layout, lookdev or Luau scripting execution stage.
    ExecutionStage,
    /// Gate Card: Deterministic sensors + optional human sign-off with `OnPass` / `OnFailRework` routing.
    VerificationGate,
    /// Utility Card: Finalize, Best-of-K branch selection, Recipe/Lesson memory curation & export.
    FinalizeCurate,
    /// Floating Canvas Tool Card (Unreal Canvas style): non-blocking draggable modular tool widget
    /// (e.g. Video Scopes, .cube 3D LUT deck, Lookdev Rig, Show Looks) persisted on the 2D Canvas.
    ToolCard,
}

impl WorkflowNodeKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::DesignBrief => "Tool Card · Design",
            Self::ReferenceBoard => "Tool/Action · Reference",
            Self::ExecutionStage => "Action Card · Execute",
            Self::VerificationGate => "Gate Card · Verify",
            Self::FinalizeCurate => "Utility · Finalize",
            Self::ToolCard => "Canvas Tool · Modular",
        }
    }
}

/// Typed directed transition / data-flow edge between Canvas cards.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowEdgeKind {
    /// Normal forward progression edge.
    Sequence,
    /// Forward edge taken when a `VerificationGate` passes.
    OnPass,
    /// Rework loop-back edge taken automatically when a `VerificationGate` fails.
    OnFailRework,
    /// Visual data/artifact flow wire (non-blocking).
    ArtifactFlow,
}

/// Artifact classification attached to any Workflow node card.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    DesignDoc,
    ReferenceImage,
    ColorScript,
    ViewportCapture,
    EntitySheet,
    LightingAovSheet,
    ClayPass,
    FalseColorPass,
    BeforeAfterDiff,
    VerificationReport,
    Checkpoint,
    LightRigPreset,
    ScopesSheet,
    CubeLut,
    ColorLookPreset,
    ScriptFile,
    Note,
}

impl ArtifactKind {
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "design" | "design_doc" | "spec" => Some(Self::DesignDoc),
            "ref" | "reference" | "reference_image" | "image" => Some(Self::ReferenceImage),
            "color_script" | "colorscript" | "mood_board" => Some(Self::ColorScript),
            "viewport" | "viewport_capture" | "shot" => Some(Self::ViewportCapture),
            "sheet" | "entity_sheet" | "multiview" => Some(Self::EntitySheet),
            "lighting_aov_sheet" | "aov" | "aov_sheet" | "debug_sheet" => {
                Some(Self::LightingAovSheet)
            }
            "clay" | "clay_pass" | "lighting_only" => Some(Self::ClayPass),
            "false_color" | "false_color_pass" | "ev" => Some(Self::FalseColorPass),
            "before_after" | "before_after_diff" | "diff" => Some(Self::BeforeAfterDiff),
            "verify" | "verification_report" | "report" => Some(Self::VerificationReport),
            "checkpoint" | "ckpt" => Some(Self::Checkpoint),
            "light_rig" | "light_rig_preset" | "rig" => Some(Self::LightRigPreset),
            "scopes" | "scopes_sheet" | "video_scopes" | "waveform" => Some(Self::ScopesSheet),
            "cube" | "cube_lut" | "lut" => Some(Self::CubeLut),
            "color_look" | "color_look_preset" | "show_look" | "look" => {
                Some(Self::ColorLookPreset)
            }
            "script" | "script_file" | "luau" => Some(Self::ScriptFile),
            "note" | "comment" => Some(Self::Note),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::DesignDoc => "Design Doc",
            Self::ReferenceImage => "Reference Image",
            Self::ColorScript => "Color Script",
            Self::ViewportCapture => "Viewport Capture",
            Self::EntitySheet => "Entity Sheet",
            Self::LightingAovSheet => "3x3 Lighting AOV",
            Self::ClayPass => "Clay (LightingOnly)",
            Self::FalseColorPass => "False Color EV",
            Self::BeforeAfterDiff => "Before/After Diff",
            Self::VerificationReport => "Verify Report",
            Self::Checkpoint => "Checkpoint",
            Self::LightRigPreset => "Master Light Rig",
            Self::ScopesSheet => "4-Panel Video Scopes",
            Self::CubeLut => ".cube 3D LUT",
            Self::ColorLookPreset => "Show Look Preset",
            Self::ScriptFile => "Luau Script",
            Self::Note => "Note",
        }
    }

    pub fn is_image(self) -> bool {
        matches!(
            self,
            Self::ReferenceImage
                | Self::ColorScript
                | Self::ViewportCapture
                | Self::EntitySheet
                | Self::LightingAovSheet
                | Self::ClayPass
                | Self::FalseColorPass
                | Self::BeforeAfterDiff
                | Self::ScopesSheet
        )
    }
}

/// Minimum artifact count required by a node's exit gate.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ArtifactRequirement {
    pub kind: ArtifactKind,
    pub min_count: usize,
}

/// Declarative exit gate rule evaluated before leaving a workflow node.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NodeGateRule {
    /// Require at least N modeling/feature requirements or contracts in the session spec.
    #[serde(default)]
    pub min_requirements: usize,
    /// Require a non-empty session goal.
    #[serde(default)]
    pub require_goal: bool,
    /// Require attached artifacts of specific kinds (e.g. >=1 `ReferenceImage`).
    #[serde(default)]
    pub required_artifacts: Vec<ArtifactRequirement>,
    /// Require explicit human approval on this node before proceeding.
    #[serde(default)]
    pub require_human_approval: bool,
    /// Deterministic verifier checks executed when this node is a `VerificationGate`.
    #[serde(default)]
    pub verify_checks: Vec<VerifyCheckKind>,
    /// Minimum verifier score (0..=100) to pass the gate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_verify_score: Option<f32>,
    /// Require `report.error_count == 0` (`report.passed == true`).
    #[serde(default)]
    pub require_zero_errors: bool,
    /// Require `RenderHealth` pass (0 NaN/Inf, valid exposure).
    #[serde(default)]
    pub require_render_health: bool,
    /// Require `splax script check` pass.
    #[serde(default)]
    pub require_script_check: bool,
    /// Require headless playtest zero errors.
    #[serde(default)]
    pub require_playtest_pass: bool,
    /// Require style-agnostic Film+Game Lighting QC sensor pass (NaN, performance budget, Grey Ball clipping).
    #[serde(default)]
    pub require_lighting_qc: bool,
    /// Require all temporary Lookdev calibration spheres (`splax_lookdev_probe`) to be removed before leaving.
    #[serde(default)]
    pub require_lookdev_removed: bool,
    /// Require style-agnostic DI Color Grading QC sensor pass (NaN, gamut clipping, dynamic range).
    #[serde(default)]
    pub require_grading_qc: bool,
}

/// Declarative node definition inside a `WorkflowDefinition`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WorkflowNodeDef {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub subtitle: String,
    pub kind: WorkflowNodeKind,
    /// Default 2D Canvas position `[x, y]` in logical canvas units.
    #[serde(default = "default_canvas_pos")]
    pub canvas_pos: [f32; 2],
    /// Default 2D Canvas card dimensions `[w, h]`.
    #[serde(default = "default_card_size")]
    pub card_size: [f32; 2],
    /// Maximum `CapabilityScope` granted to external Agents while the workflow is at this node.
    #[serde(default)]
    pub allowed_scope: CapabilityScope,
    /// Suggested MCP/CLI tool names surfaced on the card & in workflow status prompts.
    #[serde(default)]
    pub suggested_tools: Vec<String>,
    /// Declarative Harness Canvas tool IDs rendered directly on this card & inspector
    /// (e.g. `"color_scopes"`, `"cube_lut_io"`, `"grading_baseline"`, `"grading_qc"`,
    /// `"show_look_preset"`, `"lighting_baseline"`, `"lookdev_balls"`, `"clay_pass"`,
    /// `"lighting_aov"`, `"lighting_qc"`, `"light_rig_preset"`).
    #[serde(default)]
    pub canvas_tools: Vec<String>,
    /// When true, this stage is optional and can be legally skipped via `skip_optional_node`.
    #[serde(default)]
    pub optional: bool,
    /// Exit gate requirements evaluated before leaving this node.
    #[serde(default)]
    pub exit_gate: NodeGateRule,
    /// Maximum automatic rework cycles allowed before escalating to Human Director.
    #[serde(default = "default_max_rework")]
    pub max_rework_cycles: u32,
}

fn default_canvas_pos() -> [f32; 2] {
    [80.0, 120.0]
}

fn default_card_size() -> [f32; 2] {
    [280.0, 210.0]
}

fn default_max_rework() -> u32 {
    5
}

/// Directed edge definition between two nodes in a `WorkflowDefinition`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WorkflowEdgeDef {
    pub from: String,
    pub to: String,
    pub kind: WorkflowEdgeKind,
    #[serde(default)]
    pub label: String,
}

/// Complete extensible declarative Workflow template (loadable from `.splax/workflows/*.workflow.json`).
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WorkflowDefinition {
    pub id: String,
    pub name: String,
    #[serde(default = "default_wf_version")]
    pub version: u32,
    #[serde(default)]
    pub description: String,
    /// When true, the Harness strictly enforces `allowed_scope` per node and blocks premature stage skips.
    #[serde(default = "default_true")]
    pub strict_mode: bool,
    pub entry_node: String,
    pub nodes: Vec<WorkflowNodeDef>,
    pub edges: Vec<WorkflowEdgeDef>,
}

fn default_wf_version() -> u32 {
    1
}

fn default_true() -> bool {
    true
}

impl WorkflowDefinition {
    pub fn node(&self, id: &str) -> Option<&WorkflowNodeDef> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn node_mut(&mut self, id: &str) -> Option<&mut WorkflowNodeDef> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    pub fn next_on_pass(&self, from_id: &str) -> Option<&str> {
        self.edges
            .iter()
            .find(|e| {
                e.from == from_id
                    && matches!(e.kind, WorkflowEdgeKind::OnPass | WorkflowEdgeKind::Sequence)
            })
            .map(|e| e.to.as_str())
    }

    pub fn next_on_fail_rework(&self, from_id: &str) -> Option<&str> {
        self.edges
            .iter()
            .find(|e| e.from == from_id && e.kind == WorkflowEdgeKind::OnFailRework)
            .map(|e| e.to.as_str())
    }

    /// Validate structural integrity of a template (entry node exists, all edges reference valid nodes).
    pub fn validate(&self) -> Result<(), String> {
        if self.id.trim().is_empty() {
            return Err("Workflow template 'id' must not be empty".into());
        }
        if self.nodes.is_empty() {
            return Err(format!("Workflow '{}' has no nodes", self.id));
        }
        if self.node(&self.entry_node).is_none() {
            return Err(format!(
                "Workflow '{}' entry_node '{}' not found in nodes",
                self.id, self.entry_node
            ));
        }
        for edge in &self.edges {
            if self.node(&edge.from).is_none() {
                return Err(format!(
                    "Workflow '{}' edge references unknown source node '{}'",
                    self.id, edge.from
                ));
            }
            if self.node(&edge.to).is_none() {
                return Err(format!(
                    "Workflow '{}' edge references unknown target node '{}'",
                    self.id, edge.to
                ));
            }
        }
        Ok(())
    }
}

/// Live execution status of a single workflow node card.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum NodeStatus {
    Locked,
    Active,
    AwaitingApproval,
    Passed,
    Skipped,
    Failed,
    Reworking,
    EscalatedToHuman,
}

impl NodeStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Locked => "LOCKED",
            Self::Active => "ACTIVE",
            Self::AwaitingApproval => "NEEDS APPROVAL",
            Self::Passed => "PASSED",
            Self::Skipped => "SKIPPED",
            Self::Failed => "FAILED",
            Self::Reworking => "REWORKING",
            Self::EscalatedToHuman => "ESCALATED",
        }
    }
}

/// Artifact attached to a node card on the 2D Canvas.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WorkflowArtifact {
    pub id: String,
    pub kind: ArtifactKind,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inline_text: Option<String>,
    #[serde(default)]
    pub created_by: String,
    #[serde(default)]
    pub created_at_secs: u64,
}

/// Runtime state of a single node within an active `WorkflowRun`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WorkflowNodeState {
    pub status: NodeStatus,
    #[serde(default)]
    pub approved_by_human: bool,
    #[serde(default)]
    pub artifacts: Vec<WorkflowArtifact>,
    #[serde(default)]
    pub rework_count: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_gate_message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_checkpoint: Option<String>,
    #[serde(default)]
    pub updated_at_secs: u64,
}

impl Default for WorkflowNodeState {
    fn default() -> Self {
        Self {
            status: NodeStatus::Locked,
            approved_by_human: false,
            artifacts: Vec::new(),
            rework_count: 0,
            last_gate_message: None,
            last_checkpoint: None,
            updated_at_secs: 0,
        }
    }
}

/// Origin of a rework cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReworkTrigger {
    AutoSensorFail,
    HumanDirector,
}

/// Structured rework ticket created whenever a verification gate fails or a human sends work back.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ReworkTicket {
    pub id: u64,
    pub from_node: String,
    pub to_node: String,
    pub cycle: u32,
    pub triggered_by: ReworkTrigger,
    pub summary: String,
    #[serde(default)]
    pub issues: Vec<String>,
    #[serde(default)]
    pub affected_entities: Vec<u64>,
    #[serde(default)]
    pub resolved: bool,
    #[serde(default)]
    pub created_at_secs: u64,
}

/// Action kind recorded in the immutable workflow audit log.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowAuditKind {
    Initialized,
    ArtifactAttached,
    HumanApproved,
    StageAdvanced,
    OptionalNodeSkipped,
    AutoReworkTriggered,
    ManualReworkTriggered,
    AdminOverride,
    EscalatedToHuman,
}

/// Immutable audit log entry for strict workflow governance & admin overrides.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WorkflowAuditEntry {
    pub seq: u64,
    pub timestamp_secs: u64,
    pub kind: WorkflowAuditKind,
    pub actor: String,
    pub from_node: String,
    pub to_node: Option<String>,
    pub reason: String,
}

/// Sensor inputs passed into `WorkflowRun::evaluate_and_advance`.
#[derive(Clone, Debug, Default)]
pub struct GateEvalContext<'a> {
    pub goal: &'a str,
    pub requirement_count: usize,
    pub verification_report: Option<&'a VerificationReport>,
    pub render_health_ok: Option<bool>,
    pub script_check_ok: Option<bool>,
    pub playtest_ok: Option<bool>,
    pub lighting_qc_passed: Option<bool>,
    pub lighting_qc_issues: &'a [String],
    pub lookdev_probes_present: Option<usize>,
    pub grading_qc_passed: Option<bool>,
    pub grading_qc_issues: &'a [String],
    pub actor: &'a str,
    pub note: Option<&'a str>,
}

/// Deterministic outcome of evaluating the current node's exit gate.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum WorkflowTransitionOutcome {
    /// Exit gate satisfied and workflow moved forward to `next_node` (or completed if `None`).
    Advanced {
        from_node: String,
        to_node: Option<String>,
        completed: bool,
        message: String,
    },
    /// Non-gate node did not satisfy exit criteria; workflow stays on `node_id`.
    Blocked {
        node_id: String,
        missing: Vec<String>,
        message: String,
    },
    /// `VerificationGate` failed; workflow automatically looped back along `OnFailRework`.
    ReworkTriggered {
        from_node: String,
        to_node: String,
        ticket_id: u64,
        cycle: u32,
        issues: Vec<String>,
        message: String,
    },
    /// Maximum automatic rework cycles reached; escalated to Human Director.
    EscalatedToHuman {
        node_id: String,
        rework_count: u32,
        max_rework_cycles: u32,
        message: String,
    },
}

/// Active stateful execution of a `WorkflowDefinition`, embedded inside `HarnessSession`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WorkflowRun {
    pub template_id: String,
    pub template: WorkflowDefinition,
    pub current_node_id: String,
    #[serde(default)]
    pub completed: bool,
    #[serde(default)]
    pub node_states: BTreeMap<String, WorkflowNodeState>,
    #[serde(default)]
    pub rework_tickets: Vec<ReworkTicket>,
    #[serde(default)]
    pub audit_log: Vec<WorkflowAuditEntry>,
    #[serde(default = "default_one_u64")]
    pub next_ticket_id: u64,
    #[serde(default = "default_one_u64")]
    pub next_audit_seq: u64,
    #[serde(default = "default_one_u64")]
    pub next_artifact_seq: u64,
}

fn default_one_u64() -> u64 {
    1
}

impl WorkflowRun {
    pub fn new(template: WorkflowDefinition) -> Self {
        let now = unix_now_secs();
        let entry = template.entry_node.clone();
        let mut node_states = BTreeMap::new();
        for node in &template.nodes {
            let status = if node.id == entry || node.kind == WorkflowNodeKind::ToolCard {
                NodeStatus::Active
            } else {
                NodeStatus::Locked
            };
            node_states.insert(
                node.id.clone(),
                WorkflowNodeState {
                    status,
                    updated_at_secs: now,
                    ..Default::default()
                },
            );
        }
        let mut run = Self {
            template_id: template.id.clone(),
            template,
            current_node_id: entry.clone(),
            completed: false,
            node_states,
            rework_tickets: Vec::new(),
            audit_log: Vec::new(),
            next_ticket_id: 1,
            next_audit_seq: 1,
            next_artifact_seq: 1,
        };
        run.push_audit(
            WorkflowAuditKind::Initialized,
            "harness",
            &entry,
            None,
            format!("Started workflow '{}'", run.template_id),
        );
        run
    }

    pub fn current_node(&self) -> Option<&WorkflowNodeDef> {
        self.template.node(&self.current_node_id)
    }

    pub fn current_state(&self) -> Option<&WorkflowNodeState> {
        self.node_states.get(&self.current_node_id)
    }

    /// Effective `CapabilityScope` granted to external Agents at the current workflow node.
    pub fn effective_scope(&self) -> CapabilityScope {
        if !self.template.strict_mode || self.completed {
            return CapabilityScope::FullControl;
        }
        self.current_node()
            .map(|n| n.allowed_scope)
            .unwrap_or(CapabilityScope::ReadOnly)
    }

    /// Human-readable gate explanation when an external Agent is blocked by the current stage.
    pub fn stage_gate_hint(&self) -> String {
        let Some(node) = self.current_node() else {
            return "No active workflow node".into();
        };
        let mut hints = Vec::new();
        if node.exit_gate.require_goal {
            hints.push("set non-empty goal".to_string());
        }
        if node.exit_gate.min_requirements > 0 {
            hints.push(format!(
                "define >= {} requirements/contracts",
                node.exit_gate.min_requirements
            ));
        }
        for req in &node.exit_gate.required_artifacts {
            hints.push(format!(
                "attach >= {} {} via splax_workflow_attach_artifact",
                req.min_count,
                req.kind.label()
            ));
        }
        if node.exit_gate.require_human_approval {
            hints.push("obtain human approval in splax-harness (or approve_node)".to_string());
        }
        if hints.is_empty() {
            format!(
                "Active workflow '{}' is at stage '{}' (scope: {}). Advance workflow via splax_workflow_advance.",
                self.template_id,
                node.id,
                node.allowed_scope.label()
            )
        } else {
            format!(
                "Active workflow '{}' is at stage '{}' (allowed scope: {}). Complete gate first: {}; then call splax_workflow_advance.",
                self.template_id,
                node.id,
                node.allowed_scope.label(),
                hints.join("; ")
            )
        }
    }

    /// Active unresolved rework tickets targeting the current node (if any).
    pub fn active_rework_tickets(&self) -> Vec<&ReworkTicket> {
        self.rework_tickets
            .iter()
            .filter(|t| !t.resolved && t.to_node == self.current_node_id)
            .collect()
    }

    /// Collect all artifacts of a given kind across all nodes (e.g. all ReferenceImages for modeling prompt context).
    pub fn artifacts_of_kind(&self, kind: ArtifactKind) -> Vec<(&str, &WorkflowArtifact)> {
        let mut out = Vec::new();
        for (nid, st) in &self.node_states {
            for art in &st.artifacts {
                if art.kind == kind {
                    out.push((nid.as_str(), art));
                }
            }
        }
        out
    }

    pub fn attach_artifact(
        &mut self,
        node_id: Option<&str>,
        kind: ArtifactKind,
        title: impl Into<String>,
        path: Option<String>,
        inline_text: Option<String>,
        created_by: impl Into<String>,
    ) -> Result<WorkflowArtifact, String> {
        let target_id = node_id
            .map(str::to_string)
            .unwrap_or_else(|| self.current_node_id.clone());
        if self.template.node(&target_id).is_none() {
            return Err(format!(
                "Unknown workflow node '{}' in template '{}'",
                target_id, self.template_id
            ));
        }
        let id = format!("art_{:04}", self.next_artifact_seq);
        self.next_artifact_seq += 1;
        let actor = created_by.into();
        let title_str = title.into();
        let art = WorkflowArtifact {
            id,
            kind,
            title: title_str.clone(),
            path,
            inline_text,
            created_by: actor.clone(),
            created_at_secs: unix_now_secs(),
        };
        let st = self.node_states.entry(target_id.clone()).or_default();
        st.artifacts.push(art.clone());
        st.updated_at_secs = unix_now_secs();
        self.push_audit(
            WorkflowAuditKind::ArtifactAttached,
            &actor,
            &target_id,
            None,
            format!("Attached {} '{}'", kind.label(), title_str),
        );
        Ok(art)
    }

    pub fn approve_node(
        &mut self,
        node_id: Option<&str>,
        approved: bool,
        actor: &str,
        note: Option<&str>,
    ) -> Result<(), String> {
        let target_id = node_id
            .map(str::to_string)
            .unwrap_or_else(|| self.current_node_id.clone());
        if self.template.node(&target_id).is_none() {
            return Err(format!("Unknown workflow node '{target_id}'"));
        }
        let st = self.node_states.entry(target_id.clone()).or_default();
        st.approved_by_human = approved;
        st.updated_at_secs = unix_now_secs();
        if approved && st.status == NodeStatus::AwaitingApproval {
            st.status = NodeStatus::Active;
        }
        let reason = note
            .map(|n| format!("approved={approved}: {n}"))
            .unwrap_or_else(|| format!("approved={approved}"));
        self.push_audit(
            WorkflowAuditKind::HumanApproved,
            actor,
            &target_id,
            None,
            reason,
        );
        Ok(())
    }

    pub fn update_card_position(&mut self, node_id: &str, pos: [f32; 2]) -> bool {
        if let Some(node) = self.template.node_mut(node_id) {
            if pos[0].is_finite() && pos[1].is_finite() {
                node.canvas_pos = pos;
                return true;
            }
        }
        false
    }

    /// Spawn a draggable, non-blocking modular `ToolCard` onto this workflow's 2D Canvas.
    pub fn add_tool_card(
        &mut self,
        tool_id: &str,
        title: impl Into<String>,
        subtitle: impl Into<String>,
        canvas_pos: [f32; 2],
    ) -> Result<String, String> {
        let tid = tool_id.trim();
        if tid.is_empty() {
            return Err("ToolCard requires a non-empty tool_id".into());
        }
        let mut seq = 1u32;
        let node_id = loop {
            let cand = format!("tool_{tid}_{seq}");
            if self.template.node(&cand).is_none() {
                break cand;
            }
            seq += 1;
        };
        let now = unix_now_secs();
        self.template.nodes.push(WorkflowNodeDef {
            id: node_id.clone(),
            title: title.into(),
            subtitle: subtitle.into(),
            kind: WorkflowNodeKind::ToolCard,
            canvas_pos,
            card_size: [270.0, 195.0],
            allowed_scope: CapabilityScope::ReadOnly,
            suggested_tools: Vec::new(),
            canvas_tools: vec![tid.to_string()],
            optional: false,
            exit_gate: NodeGateRule::default(),
            max_rework_cycles: 0,
        });
        self.node_states.insert(
            node_id.clone(),
            WorkflowNodeState {
                status: NodeStatus::Active,
                updated_at_secs: now,
                ..Default::default()
            },
        );
        Ok(node_id)
    }

    /// Remove a standalone `ToolCard` from the 2D Canvas (refuses to delete pipeline stage nodes).
    pub fn remove_tool_card(&mut self, node_id: &str) -> Result<(), String> {
        let Some(node) = self.template.node(node_id) else {
            return Err(format!("Unknown workflow node '{node_id}'"));
        };
        if node.kind != WorkflowNodeKind::ToolCard {
            return Err(format!(
                "Node '{node_id}' is a pipeline stage ({:?}), not a removable ToolCard",
                node.kind
            ));
        }
        self.template.nodes.retain(|n| n.id != node_id);
        self.template
            .edges
            .retain(|e| e.from != node_id && e.to != node_id);
        self.node_states.remove(node_id);
        Ok(())
    }

    /// Legally skip the current stage when `node.optional == true` (marks `NodeStatus::Skipped`,
    /// writes an immutable audit entry, and advances along the next `Sequence` / `OnPass` edge).
    pub fn skip_optional_node(
        &mut self,
        actor: &str,
        note: Option<&str>,
    ) -> Result<WorkflowTransitionOutcome, String> {
        let now = unix_now_secs();
        let node_id = self.current_node_id.clone();
        let Some(node) = self.template.node(&node_id).cloned() else {
            return Err(format!("Current workflow node '{node_id}' missing from template"));
        };
        if !node.optional {
            return Err(format!(
                "Stage '{}' is mandatory (optional=false) and cannot be skipped. Use Admin Override if a force jump is required.",
                node.id
            ));
        }
        let reason = note
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("Skipped optional stage '{}'", node.title));

        if let Some(st) = self.node_states.get_mut(&node_id) {
            st.status = NodeStatus::Skipped;
            st.last_gate_message = Some(reason.clone());
            st.updated_at_secs = now;
        }
        let next_node = self.template.next_on_pass(&node_id).map(str::to_string);
        if let Some(ref next_id) = next_node {
            self.current_node_id = next_id.clone();
            if let Some(nst) = self.node_states.get_mut(next_id) {
                nst.status = NodeStatus::Active;
                nst.updated_at_secs = now;
            }
            self.completed = false;
        } else {
            self.completed = true;
        }
        let msg = match &next_node {
            Some(nxt) => format!("Optional stage '{}' skipped -> advanced to '{}'", node_id, nxt),
            None => format!("Optional final stage '{}' skipped -> workflow completed!", node_id),
        };
        self.push_audit(
            WorkflowAuditKind::OptionalNodeSkipped,
            actor,
            &node_id,
            next_node.as_deref(),
            reason,
        );
        Ok(WorkflowTransitionOutcome::Advanced {
            from_node: node_id,
            to_node: next_node,
            completed: self.completed,
            message: msg,
        })
    }

    /// Evaluate the current node's exit gate deterministically and execute the legal state transition.
    pub fn evaluate_and_advance(&mut self, ctx: &GateEvalContext<'_>) -> WorkflowTransitionOutcome {
        let now = unix_now_secs();
        let node_id = self.current_node_id.clone();
        let Some(node) = self.template.node(&node_id).cloned() else {
            return WorkflowTransitionOutcome::Blocked {
                node_id,
                missing: vec!["Current workflow node missing from template".into()],
                message: "Corrupt workflow state".into(),
            };
        };

        let gate = &node.exit_gate;
        let state = self.node_states.get(&node_id).cloned().unwrap_or_default();
        let mut missing = Vec::new();
        let mut sensor_issues = Vec::new();
        let mut affected_entities = Vec::new();

        // 1. Structural / artifact requirements
        if gate.require_goal && ctx.goal.trim().is_empty() {
            missing.push("Session goal must not be empty".to_string());
        }
        if ctx.requirement_count < gate.min_requirements {
            missing.push(format!(
                "Need >= {} requirements/contracts (currently {})",
                gate.min_requirements, ctx.requirement_count
            ));
        }
        for req in &gate.required_artifacts {
            let count = state
                .artifacts
                .iter()
                .filter(|a| {
                    a.kind == req.kind
                        || (req.kind == ArtifactKind::ColorScript
                            && a.kind == ArtifactKind::ReferenceImage)
                })
                .count();
            if count < req.min_count {
                missing.push(format!(
                    "Need >= {} '{}' artifact(s) on '{}' (currently {})",
                    req.min_count,
                    req.kind.label(),
                    node.id,
                    count
                ));
            }
        }
        if gate.require_lookdev_removed {
            if let Some(cnt) = ctx.lookdev_probes_present {
                if cnt > 0 {
                    missing.push(format!(
                        "Remove {cnt} temporary Lookdev calibration sphere(s) (`splax_lookdev_probe`) before finalizing"
                    ));
                }
            }
        }

        // 2. Deterministic verification sensors (primarily on VerificationGate)
        let mut sensor_failed = false;
        let needs_verifier = !gate.verify_checks.is_empty()
            || gate.min_verify_score.is_some()
            || gate.require_zero_errors;
        if needs_verifier {
            match ctx.verification_report {
                None => {
                    sensor_failed = true;
                    sensor_issues.push("Verification report has not been generated yet".to_string());
                }
                Some(rep) => {
                    if gate.require_zero_errors && (!rep.passed || rep.error_count > 0) {
                        sensor_failed = true;
                        sensor_issues.push(format!(
                            "Verifier reported {} error(s) (score={:.1})",
                            rep.error_count, rep.score
                        ));
                    }
                    if let Some(min_sc) = gate.min_verify_score {
                        if rep.score < min_sc {
                            sensor_failed = true;
                            sensor_issues.push(format!(
                                "Verifier score {:.1} is below minimum threshold {:.1}",
                                rep.score, min_sc
                            ));
                        }
                    }
                    for issue in &rep.issues {
                        if issue.severity == VerifySeverity::Error {
                            sensor_issues.push(format!(
                                "[{:?}] {} -> Fix: {}",
                                issue.kind, issue.diagnosis, issue.suggested_fix
                            ));
                            for &eid in &issue.entity_ids {
                                if !affected_entities.contains(&eid) {
                                    affected_entities.push(eid);
                                }
                            }
                        }
                    }
                }
            }
        }

        if gate.require_render_health {
            match ctx.render_health_ok {
                Some(true) => {}
                Some(false) => {
                    sensor_failed = true;
                    sensor_issues.push("RenderHealth failed (NaN/Inf or exposure clipping)".into());
                }
                None => {
                    sensor_failed = true;
                    sensor_issues.push("RenderHealth check has not been executed".into());
                }
            }
        }
        if gate.require_script_check {
            match ctx.script_check_ok {
                Some(true) => {}
                Some(false) => {
                    sensor_failed = true;
                    sensor_issues.push("Luau script syntax / SDK symbol check failed".into());
                }
                None => {
                    sensor_failed = true;
                    sensor_issues.push("Luau script check has not been executed".into());
                }
            }
        }
        if gate.require_playtest_pass {
            match ctx.playtest_ok {
                Some(true) => {}
                Some(false) => {
                    sensor_failed = true;
                    sensor_issues.push("Headless playtest reported runtime errors".into());
                }
                None => {
                    sensor_failed = true;
                    sensor_issues.push("Headless playtest has not been executed".into());
                }
            }
        }
        if gate.require_lighting_qc {
            match ctx.lighting_qc_passed {
                Some(true) => {}
                Some(false) => {
                    sensor_failed = true;
                    if ctx.lighting_qc_issues.is_empty() {
                        sensor_issues.push("Lighting QC gate failed".into());
                    } else {
                        sensor_issues.extend(ctx.lighting_qc_issues.iter().cloned());
                    }
                }
                None => {
                    sensor_failed = true;
                    sensor_issues.push("Lighting QC audit has not been executed yet".into());
                }
            }
        }
        if gate.require_grading_qc {
            match ctx.grading_qc_passed {
                Some(true) => {}
                Some(false) => {
                    sensor_failed = true;
                    if ctx.grading_qc_issues.is_empty() {
                        sensor_issues.push("DI Color Grading QC gate failed".into());
                    } else {
                        sensor_issues.extend(ctx.grading_qc_issues.iter().cloned());
                    }
                }
                None => {
                    sensor_failed = true;
                    sensor_issues.push("DI Color Grading QC audit has not been executed yet".into());
                }
            }
        }

        // 3. Human approval requirement
        if gate.require_human_approval && !state.approved_by_human {
            missing.push(format!(
                "Human Director approval required on stage '{}'",
                node.id
            ));
        }

        // ── Decision Branch A: VerificationGate failed -> Automatic OnFailRework! ──
        if node.kind == WorkflowNodeKind::VerificationGate && sensor_failed {
            let next_rework = state.rework_count + 1;
            if next_rework > node.max_rework_cycles {
                if let Some(st) = self.node_states.get_mut(&node_id) {
                    st.status = NodeStatus::EscalatedToHuman;
                    st.rework_count = next_rework;
                    st.last_gate_message = Some(format!(
                        "Exceeded max rework cycles ({}); escalated to Human Director",
                        node.max_rework_cycles
                    ));
                    st.updated_at_secs = now;
                }
                let msg = format!(
                    "Verification gate '{}' failed after {} rework cycles (max {}). Escalated to Human Director.",
                    node.id, next_rework, node.max_rework_cycles
                );
                self.push_audit(
                    WorkflowAuditKind::EscalatedToHuman,
                    ctx.actor,
                    &node_id,
                    None,
                    msg.clone(),
                );
                return WorkflowTransitionOutcome::EscalatedToHuman {
                    node_id,
                    rework_count: next_rework,
                    max_rework_cycles: node.max_rework_cycles,
                    message: msg,
                };
            }

            if let Some(rework_target) = self.template.next_on_fail_rework(&node_id).map(str::to_string) {
                let ticket_id = self.next_ticket_id;
                self.next_ticket_id += 1;
                let summary = format!(
                    "Verification '{}' failed (cycle {}/{}): {} issue(s) must be fixed before re-verifying",
                    node.id,
                    next_rework,
                    node.max_rework_cycles,
                    sensor_issues.len()
                );
                let ticket = ReworkTicket {
                    id: ticket_id,
                    from_node: node_id.clone(),
                    to_node: rework_target.clone(),
                    cycle: next_rework,
                    triggered_by: ReworkTrigger::AutoSensorFail,
                    summary: summary.clone(),
                    issues: sensor_issues.clone(),
                    affected_entities,
                    resolved: false,
                    created_at_secs: now,
                };
                self.rework_tickets.push(ticket);

                if let Some(st) = self.node_states.get_mut(&node_id) {
                    st.status = NodeStatus::Failed;
                    st.rework_count = next_rework;
                    st.last_gate_message = Some(summary.clone());
                    st.updated_at_secs = now;
                }
                if let Some(target_st) = self.node_states.get_mut(&rework_target) {
                    target_st.status = NodeStatus::Reworking;
                    target_st.approved_by_human = false;
                    target_st.rework_count += 1;
                    target_st.last_gate_message = Some(format!("Rework Ticket #{ticket_id}: {summary}"));
                    target_st.updated_at_secs = now;
                }
                self.current_node_id = rework_target.clone();
                self.push_audit(
                    WorkflowAuditKind::AutoReworkTriggered,
                    ctx.actor,
                    &node_id,
                    Some(&rework_target),
                    summary.clone(),
                );
                return WorkflowTransitionOutcome::ReworkTriggered {
                    from_node: node_id,
                    to_node: rework_target,
                    ticket_id,
                    cycle: next_rework,
                    issues: sensor_issues,
                    message: summary,
                };
            }
        }

        // ── Decision Branch B: Blocked on missing artifacts / approval / requirements ──
        let mut all_missing = missing;
        all_missing.extend(sensor_issues);
        if !all_missing.is_empty() {
            let awaiting_only_approval = all_missing.len() == 1
                && gate.require_human_approval
                && !state.approved_by_human;
            if let Some(st) = self.node_states.get_mut(&node_id) {
                st.status = if awaiting_only_approval {
                    NodeStatus::AwaitingApproval
                } else {
                    NodeStatus::Active
                };
                st.last_gate_message = Some(all_missing.join("; "));
                st.updated_at_secs = now;
            }
            let message = format!(
                "Stage '{}' gate blocked: {}",
                node.id,
                all_missing.join("; ")
            );
            return WorkflowTransitionOutcome::Blocked {
                node_id,
                missing: all_missing,
                message,
            };
        }

        // ── Decision Branch C: Passed -> Advance along Sequence / OnPass edge ──
        for ticket in &mut self.rework_tickets {
            if !ticket.resolved && (ticket.to_node == node_id || ticket.from_node == node_id) {
                ticket.resolved = true;
            }
        }
        if let Some(st) = self.node_states.get_mut(&node_id) {
            st.status = NodeStatus::Passed;
            st.last_gate_message = Some(
                ctx.note
                    .map(str::to_string)
                    .unwrap_or_else(|| "Gate passed".to_string()),
            );
            st.updated_at_secs = now;
        }

        let next_node = self.template.next_on_pass(&node_id).map(str::to_string);
        if let Some(ref next_id) = next_node {
            self.current_node_id = next_id.clone();
            if let Some(nst) = self.node_states.get_mut(next_id) {
                nst.status = NodeStatus::Active;
                nst.updated_at_secs = now;
            }
            self.completed = false;
        } else {
            self.completed = true;
        }

        let msg = match &next_node {
            Some(nxt) => format!("Stage '{}' passed -> advanced to '{}'", node_id, nxt),
            None => format!("Final stage '{}' passed -> workflow completed!", node_id),
        };
        self.push_audit(
            WorkflowAuditKind::StageAdvanced,
            ctx.actor,
            &node_id,
            next_node.as_deref(),
            msg.clone(),
        );
        WorkflowTransitionOutcome::Advanced {
            from_node: node_id,
            to_node: next_node,
            completed: self.completed,
            message: msg,
        }
    }

    /// Explicit Human Director rework transition (e.g. send `verify`/`modeling` back to `reference` or `design`).
    pub fn manual_rework(
        &mut self,
        target_node_id: &str,
        reason: &str,
        actor: &str,
    ) -> Result<ReworkTicket, String> {
        let reason_trimmed = reason.trim();
        if reason_trimmed.is_empty() {
            return Err("Manual rework requires a non-empty reason".into());
        }
        if self.template.node(target_node_id).is_none() {
            return Err(format!("Unknown workflow node '{target_node_id}'"));
        }
        let now = unix_now_secs();
        let from_node = self.current_node_id.clone();
        let ticket_id = self.next_ticket_id;
        self.next_ticket_id += 1;
        let cycle = self
            .node_states
            .get(target_node_id)
            .map(|s| s.rework_count + 1)
            .unwrap_or(1);

        let ticket = ReworkTicket {
            id: ticket_id,
            from_node: from_node.clone(),
            to_node: target_node_id.to_string(),
            cycle,
            triggered_by: ReworkTrigger::HumanDirector,
            summary: format!("Human rework ({from_node} -> {target_node_id}): {reason_trimmed}"),
            issues: vec![reason_trimmed.to_string()],
            affected_entities: Vec::new(),
            resolved: false,
            created_at_secs: now,
        };
        self.rework_tickets.push(ticket.clone());

        // Reset downstream nodes from target onward so strict gates re-validate cleanly
        let target_idx = self
            .template
            .nodes
            .iter()
            .position(|n| n.id == target_node_id)
            .unwrap_or(0);
        for (idx, n) in self.template.nodes.iter().enumerate() {
            if n.kind == WorkflowNodeKind::ToolCard {
                continue;
            }
            if idx == target_idx {
                if let Some(st) = self.node_states.get_mut(&n.id) {
                    st.status = NodeStatus::Reworking;
                    st.approved_by_human = false;
                    st.rework_count = cycle;
                    st.last_gate_message = Some(format!("Manual rework #{ticket_id}: {reason_trimmed}"));
                    st.updated_at_secs = now;
                }
            } else if idx > target_idx {
                if let Some(st) = self.node_states.get_mut(&n.id) {
                    st.status = NodeStatus::Locked;
                    st.approved_by_human = false;
                    st.updated_at_secs = now;
                }
            }
        }
        self.current_node_id = target_node_id.to_string();
        self.completed = false;
        self.push_audit(
            WorkflowAuditKind::ManualReworkTriggered,
            actor,
            &from_node,
            Some(target_node_id),
            reason_trimmed.to_string(),
        );
        Ok(ticket)
    }

    /// Audited Admin Override: jump to a target node even if gates are unsatisfied, requiring a non-empty audit reason.
    pub fn admin_override_advance(
        &mut self,
        target_node_id: &str,
        reason: &str,
        operator: &str,
    ) -> Result<WorkflowAuditEntry, String> {
        let reason_trimmed = reason.trim();
        if reason_trimmed.is_empty() {
            return Err("Admin Override requires an explicit non-empty audit reason".into());
        }
        if self.template.node(target_node_id).is_none() {
            return Err(format!("Unknown workflow node '{target_node_id}'"));
        }
        let now = unix_now_secs();
        let from_node = self.current_node_id.clone();
        if let Some(st) = self.node_states.get_mut(&from_node) {
            st.status = NodeStatus::Passed;
            st.last_gate_message = Some(format!("ADMIN OVERRIDE by {operator}: {reason_trimmed}"));
            st.updated_at_secs = now;
        }
        if let Some(st) = self.node_states.get_mut(target_node_id) {
            st.status = NodeStatus::Active;
            st.updated_at_secs = now;
        }
        self.current_node_id = target_node_id.to_string();
        self.completed = false;
        let entry = self.push_audit(
            WorkflowAuditKind::AdminOverride,
            operator,
            &from_node,
            Some(target_node_id),
            format!("OVERRIDE: {reason_trimmed}"),
        );
        Ok(entry)
    }

    fn push_audit(
        &mut self,
        kind: WorkflowAuditKind,
        actor: &str,
        from_node: &str,
        to_node: Option<&str>,
        reason: String,
    ) -> WorkflowAuditEntry {
        let entry = WorkflowAuditEntry {
            seq: self.next_audit_seq,
            timestamp_secs: unix_now_secs(),
            kind,
            actor: actor.to_string(),
            from_node: from_node.to_string(),
            to_node: to_node.map(str::to_string),
            reason,
        };
        self.next_audit_seq += 1;
        self.audit_log.push(entry.clone());
        entry
    }
}

// ── Built-in Extensible Workflow Templates ───────────────────────────────────

/// Built-in Template #1: Strict 3D Modeling Workflow
/// `设计 (Design)` -> `参考图 (Reference)` -> `建模 (Modeling)` -> `校验 (Verify)` (⟲ fail -> `建模`) -> `交付 (Finalize)`
pub fn builtin_modeling_strict_template() -> WorkflowDefinition {
    WorkflowDefinition {
        id: "modeling_strict".to_string(),
        name: "严格 3D 建模工作流 (Design → Ref → Model → Verify)".to_string(),
        version: 1,
        description: "Strict Unreal-Canvas-style 3D asset & scene modeling pipeline enforcing Design Brief -> Approved Reference Images -> 3D Modeling -> Deterministic Verification (auto-rework loop on failure) -> Finalize.".to_string(),
        strict_mode: true,
        entry_node: "design".to_string(),
        nodes: vec![
            WorkflowNodeDef {
                id: "design".to_string(),
                title: "1. 设计 (Design)".to_string(),
                subtitle: "目标、风格预设、尺寸边界与验收契约".to_string(),
                kind: WorkflowNodeKind::DesignBrief,
                canvas_pos: [60.0, 140.0],
                card_size: [280.0, 225.0],
                allowed_scope: CapabilityScope::ReadOnly,
                suggested_tools: vec![
                    "splax_workflow_status".into(),
                    "splax_workflow_attach_artifact".into(),
                    "splax_memory_search".into(),
                ],
                canvas_tools: Vec::new(),
                optional: false,
                exit_gate: NodeGateRule {
                    require_goal: true,
                    min_requirements: 1,
                    ..Default::default()
                },
                max_rework_cycles: 3,
            },
            WorkflowNodeDef {
                id: "reference".to_string(),
                title: "2. 参考图 (Reference)".to_string(),
                subtitle: "导入 / 视口抓图 / Agent 或 Provider 生图 + 人工确认".to_string(),
                kind: WorkflowNodeKind::ReferenceBoard,
                canvas_pos: [410.0, 140.0],
                card_size: [310.0, 260.0],
                allowed_scope: CapabilityScope::ReadOnly,
                suggested_tools: vec![
                    "splax_workflow_attach_artifact".into(),
                    "splax_render".into(),
                    "splax_workflow_advance".into(),
                ],
                canvas_tools: Vec::new(),
                optional: false,
                exit_gate: NodeGateRule {
                    required_artifacts: vec![ArtifactRequirement {
                        kind: ArtifactKind::ReferenceImage,
                        min_count: 1,
                    }],
                    require_human_approval: true,
                    ..Default::default()
                },
                max_rework_cycles: 5,
            },
            WorkflowNodeDef {
                id: "modeling".to_string(),
                title: "3. 建模 (Modeling)".to_string(),
                subtitle: "解锁 3D 场景构建、Luau PTC、布局求解与表面质感".to_string(),
                kind: WorkflowNodeKind::ExecutionStage,
                canvas_pos: [790.0, 140.0],
                card_size: [300.0, 250.0],
                allowed_scope: CapabilityScope::FullControl,
                suggested_tools: vec![
                    "splax_ptc_luau".into(),
                    "splax_exec".into(),
                    "splax_layout_solve".into(),
                    "splax_describe".into(),
                ],
                canvas_tools: Vec::new(),
                optional: false,
                exit_gate: NodeGateRule::default(),
                max_rework_cycles: 5,
            },
            WorkflowNodeDef {
                id: "verify".to_string(),
                title: "4. 校验 (Verify)".to_string(),
                subtitle: "确定性几何/接地/穿插/完整性校验（不通过自动返工）".to_string(),
                kind: WorkflowNodeKind::VerificationGate,
                canvas_pos: [1160.0, 140.0],
                card_size: [310.0, 260.0],
                allowed_scope: CapabilityScope::ReadOnly,
                suggested_tools: vec![
                    "splax_verify".into(),
                    "splax_scene_validate".into(),
                    "splax_inspect".into(),
                    "splax_workflow_advance".into(),
                ],
                canvas_tools: Vec::new(),
                optional: false,
                exit_gate: NodeGateRule {
                    verify_checks: vec![
                        VerifyCheckKind::SceneIntegrity,
                        VerifyCheckKind::Geometry,
                        VerifyCheckKind::Support,
                        VerifyCheckKind::Clearance,
                        VerifyCheckKind::ScaleProportion,
                        VerifyCheckKind::ResourceBudget,
                    ],
                    min_verify_score: Some(85.0),
                    require_zero_errors: true,
                    require_render_health: false,
                    ..Default::default()
                },
                max_rework_cycles: 5,
            },
            WorkflowNodeDef {
                id: "finalize".to_string(),
                title: "5. 交付 (Finalize)".to_string(),
                subtitle: "Best-of-K 选优、Recipe/Lesson 沉淀与场景导出".to_string(),
                kind: WorkflowNodeKind::FinalizeCurate,
                canvas_pos: [1540.0, 140.0],
                card_size: [275.0, 215.0],
                allowed_scope: CapabilityScope::FullControl,
                suggested_tools: vec![
                    "splax_save_scene".into(),
                    "splax_render".into(),
                    "splax_memory_search".into(),
                ],
                canvas_tools: Vec::new(),
                optional: false,
                exit_gate: NodeGateRule::default(),
                max_rework_cycles: 1,
            },
        ],
        edges: vec![
            WorkflowEdgeDef {
                from: "design".into(),
                to: "reference".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "设计定稿".into(),
            },
            WorkflowEdgeDef {
                from: "reference".into(),
                to: "modeling".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "参考图确认 · 解锁建模".into(),
            },
            WorkflowEdgeDef {
                from: "modeling".into(),
                to: "verify".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "提交校验".into(),
            },
            WorkflowEdgeDef {
                from: "verify".into(),
                to: "finalize".into(),
                kind: WorkflowEdgeKind::OnPass,
                label: "校验通过 (Pass)".into(),
            },
            WorkflowEdgeDef {
                from: "verify".into(),
                to: "modeling".into(),
                kind: WorkflowEdgeKind::OnFailRework,
                label: "校验不通过 → 自动返工".into(),
            },
            WorkflowEdgeDef {
                from: "design".into(),
                to: "modeling".into(),
                kind: WorkflowEdgeKind::ArtifactFlow,
                label: "契约约束".into(),
            },
        ],
    }
}

/// Built-in Template #2: Extensible Gameplay / Luau Feature Workflow
/// Demonstrates multi-workflow extensibility on top of the same Harness engine.
pub fn builtin_gameplay_feature_template() -> WorkflowDefinition {
    WorkflowDefinition {
        id: "gameplay_feature".to_string(),
        name: "Gameplay / Luau 功能开发工作流 (Spec → Impl → Test)".to_string(),
        version: 1,
        description: "Strict Gameplay & Luau scripting workflow: Feature Contract -> Luau & ECS Implementation -> Script Check & Headless Playtest Gate (auto-rework on error) -> Finalize.".to_string(),
        strict_mode: true,
        entry_node: "design".to_string(),
        nodes: vec![
            WorkflowNodeDef {
                id: "design".to_string(),
                title: "1. 功能契约 (Design)".to_string(),
                subtitle: "交互规则、事件总线与可验证测试契约".to_string(),
                kind: WorkflowNodeKind::DesignBrief,
                canvas_pos: [80.0, 150.0],
                card_size: [280.0, 220.0],
                allowed_scope: CapabilityScope::ReadOnly,
                suggested_tools: vec!["splax_tool_search".into(), "splax_describe".into()],
                canvas_tools: Vec::new(),
                optional: false,
                exit_gate: NodeGateRule {
                    require_goal: true,
                    min_requirements: 1,
                    ..Default::default()
                },
                max_rework_cycles: 3,
            },
            WorkflowNodeDef {
                id: "implement".to_string(),
                title: "2. 实现 (Implement)".to_string(),
                subtitle: "编写 Luau 脚本、装配实体与绑定输入/触发器".to_string(),
                kind: WorkflowNodeKind::ExecutionStage,
                canvas_pos: [440.0, 150.0],
                card_size: [300.0, 240.0],
                allowed_scope: CapabilityScope::FullControl,
                suggested_tools: vec![
                    "splax_ptc_luau".into(),
                    "splax_script_check".into(),
                    "splax_exec".into(),
                ],
                canvas_tools: Vec::new(),
                optional: false,
                exit_gate: NodeGateRule::default(),
                max_rework_cycles: 5,
            },
            WorkflowNodeDef {
                id: "verify_gameplay".to_string(),
                title: "3. 脚本与试玩校验 (Verify)".to_string(),
                subtitle: "静态语法 + SDK 符号校验 + 无头多帧试玩 + 场景完整性".to_string(),
                kind: WorkflowNodeKind::VerificationGate,
                canvas_pos: [820.0, 150.0],
                card_size: [310.0, 250.0],
                allowed_scope: CapabilityScope::ReadOnly,
                suggested_tools: vec![
                    "splax_script_check".into(),
                    "splax_scene_validate".into(),
                    "splax_workflow_advance".into(),
                ],
                canvas_tools: Vec::new(),
                optional: false,
                exit_gate: NodeGateRule {
                    verify_checks: vec![VerifyCheckKind::SceneIntegrity],
                    require_zero_errors: true,
                    require_script_check: true,
                    require_playtest_pass: false,
                    ..Default::default()
                },
                max_rework_cycles: 5,
            },
            WorkflowNodeDef {
                id: "finalize".to_string(),
                title: "4. 交付 (Finalize)".to_string(),
                subtitle: "保存场景与脚本验收记录".to_string(),
                kind: WorkflowNodeKind::FinalizeCurate,
                canvas_pos: [1200.0, 150.0],
                card_size: [275.0, 210.0],
                allowed_scope: CapabilityScope::FullControl,
                suggested_tools: vec!["splax_save_scene".into()],
                canvas_tools: Vec::new(),
                optional: false,
                exit_gate: NodeGateRule::default(),
                max_rework_cycles: 1,
            },
        ],
        edges: vec![
            WorkflowEdgeDef {
                from: "design".into(),
                to: "implement".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "契约定稿".into(),
            },
            WorkflowEdgeDef {
                from: "implement".into(),
                to: "verify_gameplay".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "提交校验".into(),
            },
            WorkflowEdgeDef {
                from: "verify_gameplay".into(),
                to: "finalize".into(),
                kind: WorkflowEdgeKind::OnPass,
                label: "通过 (Pass)".into(),
            },
            WorkflowEdgeDef {
                from: "verify_gameplay".into(),
                to: "implement".into(),
                kind: WorkflowEdgeKind::OnFailRework,
                label: "校验不通过 → 自动返工".into(),
            },
        ],
    }
}

/// Built-in Template #3: Film + Game Cinematic Lighting Workflow (`lighting_cinematic`)
/// `1. 色稿与企划` -> `2. 基线校准与锁定 (Lookdev 灰球/镜面球 + 几何硬锁)` -> `3. 主光与影调塑形 (白模优先)`
/// -> `4. 实用光、氛围与调色` -> `5. 仪器质检 & Dailies 审片` (⟲ fail -> `3. 主光塑形`) -> `6. 交付与母版沉淀`
pub fn builtin_lighting_cinematic_template() -> WorkflowDefinition {
    WorkflowDefinition {
        id: "lighting_cinematic".to_string(),
        name: "影视级游戏打光工作流 (ColorScript → Lookdev → Key → Grade → Dailies)".to_string(),
        version: 1,
        description: "Film & AAA game layered lighting pipeline with engine-enforced LightingAuthor geometry lock, 18% Grey/Chrome Lookdev calibration balls, Clay (LightingOnly) master key pass, style-agnostic Lighting QC + 3x3 AOV Dailies review, and Master Light Rig preset export.".to_string(),
        strict_mode: true,
        entry_node: "color_script".to_string(),
        nodes: vec![
            WorkflowNodeDef {
                id: "color_script".to_string(),
                title: "1. 色稿与企划 (Color Script)".to_string(),
                subtitle: "叙事情绪、焦点主体、色稿参考图与人工确认".to_string(),
                kind: WorkflowNodeKind::ReferenceBoard,
                canvas_pos: [40.0, 140.0],
                card_size: [295.0, 260.0],
                allowed_scope: CapabilityScope::ReadOnly,
                suggested_tools: vec![
                    "splax_workflow_attach_artifact".into(),
                    "splax_workflow_status".into(),
                    "splax_lighting_rig_preset".into(),
                ],
                canvas_tools: Vec::new(),
                optional: false,
                exit_gate: NodeGateRule {
                    require_goal: true,
                    min_requirements: 1,
                    required_artifacts: vec![ArtifactRequirement {
                        kind: ArtifactKind::ColorScript,
                        min_count: 1,
                    }],
                    require_human_approval: true,
                    ..Default::default()
                },
                max_rework_cycles: 5,
            },
            WorkflowNodeDef {
                id: "baseline_lookdev".to_string(),
                title: "2. 基线校准与锁定 (Lookdev)".to_string(),
                subtitle: "锁定几何体 · 锁Manual EV100/ACES · 拍Before基线 · 放18%灰球/镜面球".to_string(),
                kind: WorkflowNodeKind::ExecutionStage,
                canvas_pos: [400.0, 140.0],
                card_size: [305.0, 260.0],
                allowed_scope: CapabilityScope::LightingAuthor,
                suggested_tools: vec![
                    "splax_lighting_lookdev_rig".into(),
                    "splax_render".into(),
                    "splax_exec".into(),
                ],
                canvas_tools: vec!["lighting_baseline".into(), "lookdev_balls".into()],
                optional: false,
                exit_gate: NodeGateRule {
                    required_artifacts: vec![ArtifactRequirement {
                        kind: ArtifactKind::ViewportCapture,
                        min_count: 1,
                    }],
                    ..Default::default()
                },
                max_rework_cycles: 3,
            },
            WorkflowNodeDef {
                id: "master_key".to_string(),
                title: "3. 主光与影调塑形 (Master Key)".to_string(),
                subtitle: "LGT_Sky/Key/Fill/Rim 分层布光 · 先过白模(LightingOnly)与灰球光比".to_string(),
                kind: WorkflowNodeKind::ExecutionStage,
                canvas_pos: [770.0, 140.0],
                card_size: [305.0, 260.0],
                allowed_scope: CapabilityScope::LightingAuthor,
                suggested_tools: vec![
                    "splax_ptc_luau".into(),
                    "splax_lighting_audit".into(),
                    "splax_render".into(),
                    "splax_workflow_attach_artifact".into(),
                ],
                canvas_tools: vec!["clay_pass".into(), "lighting_qc".into()],
                optional: false,
                exit_gate: NodeGateRule {
                    required_artifacts: vec![ArtifactRequirement {
                        kind: ArtifactKind::ClayPass,
                        min_count: 1,
                    }],
                    ..Default::default()
                },
                max_rework_cycles: 6,
            },
            WorkflowNodeDef {
                id: "atmosphere_grading".to_string(),
                title: "4. 实用光、氛围与调色 (Grading)".to_string(),
                subtitle: "LGT_Practical · Froxel体积雾 · 32³ LUT调色 · 清理校准球".to_string(),
                kind: WorkflowNodeKind::ExecutionStage,
                canvas_pos: [1140.0, 140.0],
                card_size: [305.0, 260.0],
                allowed_scope: CapabilityScope::LightingAuthor,
                suggested_tools: vec![
                    "splax_exec".into(),
                    "splax_lighting_lookdev_rig".into(),
                    "splax_render_debug_sheet".into(),
                ],
                canvas_tools: vec!["lookdev_balls".into(), "lighting_aov".into()],
                optional: false,
                exit_gate: NodeGateRule::default(),
                max_rework_cycles: 6,
            },
            WorkflowNodeDef {
                id: "verify_dailies".to_string(),
                title: "5. 仪器质检 & Dailies 审片".to_string(),
                subtitle: "硬红线QC + 灰球/可读性 + 3x3 AOV/FalseColor/Before-After审片".to_string(),
                kind: WorkflowNodeKind::VerificationGate,
                canvas_pos: [1510.0, 140.0],
                card_size: [320.0, 280.0],
                allowed_scope: CapabilityScope::ReadOnly,
                suggested_tools: vec![
                    "splax_lighting_audit".into(),
                    "splax_render_debug_sheet".into(),
                    "splax_workflow_advance".into(),
                ],
                canvas_tools: vec!["lighting_qc".into(), "lighting_aov".into()],
                optional: false,
                exit_gate: NodeGateRule {
                    require_lighting_qc: true,
                    require_human_approval: true,
                    ..Default::default()
                },
                max_rework_cycles: 6,
            },
            WorkflowNodeDef {
                id: "finalize_rig".to_string(),
                title: "6. 交付与母版沉淀 (Master Rig)".to_string(),
                subtitle: "确认校准球零残留 · 保存场景 · 导出可复用 Master Light Rig".to_string(),
                kind: WorkflowNodeKind::FinalizeCurate,
                canvas_pos: [1895.0, 140.0],
                card_size: [285.0, 230.0],
                allowed_scope: CapabilityScope::LightingAuthor,
                suggested_tools: vec![
                    "splax_lighting_rig_preset".into(),
                    "splax_lighting_lookdev_rig".into(),
                    "splax_save_scene".into(),
                ],
                canvas_tools: vec!["lookdev_balls".into(), "light_rig_preset".into()],
                optional: false,
                exit_gate: NodeGateRule {
                    require_lookdev_removed: true,
                    ..Default::default()
                },
                max_rework_cycles: 2,
            },
        ],
        edges: vec![
            WorkflowEdgeDef {
                from: "color_script".into(),
                to: "baseline_lookdev".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "色稿批准 · 锁几何体".into(),
            },
            WorkflowEdgeDef {
                from: "baseline_lookdev".into(),
                to: "master_key".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "基线 & 校准球就绪".into(),
            },
            WorkflowEdgeDef {
                from: "master_key".into(),
                to: "atmosphere_grading".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "白模光影通过".into(),
            },
            WorkflowEdgeDef {
                from: "atmosphere_grading".into(),
                to: "verify_dailies".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "提交 Dailies".into(),
            },
            WorkflowEdgeDef {
                from: "verify_dailies".into(),
                to: "finalize_rig".into(),
                kind: WorkflowEdgeKind::OnPass,
                label: "QC + 导演批准 (Pass)".into(),
            },
            WorkflowEdgeDef {
                from: "verify_dailies".into(),
                to: "master_key".into(),
                kind: WorkflowEdgeKind::OnFailRework,
                label: "硬 QC 不通过 → 自动返工主光".into(),
            },
            WorkflowEdgeDef {
                from: "color_script".into(),
                to: "verify_dailies".into(),
                kind: WorkflowEdgeKind::ArtifactFlow,
                label: "色稿参考指纹".into(),
            },
        ],
    }
}

/// Built-in Template #4: Film DI Color Grading Workflow (`color_grading_di`)
/// `1. 风格企划与参考静帧` -> `2. 色彩管线定标与中性基线 (GradingAuthor 几何+灯光双锁)`
/// -> `3. 一级校色与曝光平衡 (示波器门禁)` -> `4. 分区风格定调 & .cube LUT`
/// -> `5. 光学收尾 [可选: optional=true]` -> `6. 示波器质检 & 客户审片` (⟲ fail -> `3. 一级校色`)
/// -> `7. 交付与母版 Look / 33³ .cube 沉淀`
/// + 2 pre-placed draggable Canvas `ToolCard`s (`Scopes Monitor` & `.cube LUT Deck`).
pub fn builtin_color_grading_di_template() -> WorkflowDefinition {
    WorkflowDefinition {
        id: "color_grading_di".to_string(),
        name: "影视 DI 调色工作流 (Ref → Pipeline → Primary → Look/.cube → [Opt] → Scopes QC)".to_string(),
        version: 1,
        description: "Film DI (DaVinci Resolve / ACES) color grading workflow with GradingAuthor fence (locks BOTH geometry & 3D lights), 4-Panel Broadcast Video Scopes, bidirectional .cube 3D LUT GPU compositing/export, optional skippable Optical Finishing, and portable Show Look presets.".to_string(),
        strict_mode: true,
        entry_node: "look_brief".to_string(),
        nodes: vec![
            WorkflowNodeDef {
                id: "look_brief".to_string(),
                title: "1. 风格企划与参考静帧 (Look Brief)".to_string(),
                subtitle: "参考电影静帧、色彩目标与人工确认 (锁写)".to_string(),
                kind: WorkflowNodeKind::ReferenceBoard,
                canvas_pos: [40.0, 120.0],
                card_size: [295.0, 260.0],
                allowed_scope: CapabilityScope::ReadOnly,
                suggested_tools: vec![
                    "splax_workflow_attach_artifact".into(),
                    "splax_color_look_preset".into(),
                    "splax_workflow_status".into(),
                ],
                canvas_tools: vec!["show_look_preset".into()],
                optional: false,
                exit_gate: NodeGateRule {
                    require_goal: true,
                    min_requirements: 1,
                    required_artifacts: vec![ArtifactRequirement {
                        kind: ArtifactKind::ReferenceImage,
                        min_count: 1,
                    }],
                    require_human_approval: true,
                    ..Default::default()
                },
                max_rework_cycles: 5,
            },
            WorkflowNodeDef {
                id: "color_pipeline_base".to_string(),
                title: "2. 色彩管线定标 (Pipeline Base)".to_string(),
                subtitle: "锁几何+灯光 · 切ACEScg/Tonemap · 归零色轮 · 拍Ungraded Before".to_string(),
                kind: WorkflowNodeKind::ExecutionStage,
                canvas_pos: [395.0, 120.0],
                card_size: [305.0, 260.0],
                allowed_scope: CapabilityScope::GradingAuthor,
                suggested_tools: vec![
                    "splax_color_scopes".into(),
                    "splax_exec".into(),
                    "splax_render".into(),
                ],
                canvas_tools: vec!["grading_baseline".into(), "color_scopes".into()],
                optional: false,
                exit_gate: NodeGateRule {
                    required_artifacts: vec![ArtifactRequirement {
                        kind: ArtifactKind::ViewportCapture,
                        min_count: 1,
                    }],
                    ..Default::default()
                },
                max_rework_cycles: 3,
            },
            WorkflowNodeDef {
                id: "primary_balance".to_string(),
                title: "3. 一级校色平衡 (Primary)".to_string(),
                subtitle: "EV100 / 白平衡 K+Tint / Global 对比度-饱和度-黑位 / 四联示波器校验".to_string(),
                kind: WorkflowNodeKind::ExecutionStage,
                canvas_pos: [760.0, 120.0],
                card_size: [305.0, 260.0],
                allowed_scope: CapabilityScope::GradingAuthor,
                suggested_tools: vec![
                    "splax_color_scopes".into(),
                    "splax_color_grading_audit".into(),
                    "splax_exec".into(),
                ],
                canvas_tools: vec!["color_scopes".into(), "grading_qc".into()],
                optional: false,
                exit_gate: NodeGateRule {
                    required_artifacts: vec![ArtifactRequirement {
                        kind: ArtifactKind::ScopesSheet,
                        min_count: 1,
                    }],
                    ..Default::default()
                },
                max_rework_cycles: 6,
            },
            WorkflowNodeDef {
                id: "creative_look".to_string(),
                title: "4. 分区风格定调 (Creative Look)".to_string(),
                subtitle: "Shadows / Midtones / Highlights 3段色轮 · 导入或微调 .cube 3D LUT".to_string(),
                kind: WorkflowNodeKind::ExecutionStage,
                canvas_pos: [1125.0, 120.0],
                card_size: [305.0, 260.0],
                allowed_scope: CapabilityScope::GradingAuthor,
                suggested_tools: vec![
                    "splax_color_lut".into(),
                    "splax_color_scopes".into(),
                    "splax_exec".into(),
                ],
                canvas_tools: vec!["cube_lut_io".into(), "color_scopes".into()],
                optional: false,
                exit_gate: NodeGateRule::default(),
                max_rework_cycles: 6,
            },
            WorkflowNodeDef {
                id: "optical_finishing".to_string(),
                title: "5. 光学收尾 [可选] (Optical)".to_string(),
                subtitle: "可选：35mm Halation/Bloom · 暗角 · 色散 · 颗粒 · 8-bit抖动 · DoF（可一键跳过）".to_string(),
                kind: WorkflowNodeKind::ExecutionStage,
                canvas_pos: [1490.0, 120.0],
                card_size: [305.0, 260.0],
                allowed_scope: CapabilityScope::GradingAuthor,
                suggested_tools: vec![
                    "splax_exec".into(),
                    "splax_color_scopes".into(),
                    "splax_workflow_advance".into(),
                ],
                canvas_tools: vec!["color_scopes".into()],
                optional: true,
                exit_gate: NodeGateRule::default(),
                max_rework_cycles: 4,
            },
            WorkflowNodeDef {
                id: "scopes_qc_screening".to_string(),
                title: "6. 示波器质检 & 客户审片".to_string(),
                subtitle: "硬QC(零NaN/单通道色域裁剪/动态范围) + 四联示波器 + Before/After审片".to_string(),
                kind: WorkflowNodeKind::VerificationGate,
                canvas_pos: [1855.0, 120.0],
                card_size: [325.0, 285.0],
                allowed_scope: CapabilityScope::ReadOnly,
                suggested_tools: vec![
                    "splax_color_grading_audit".into(),
                    "splax_color_scopes".into(),
                    "splax_workflow_advance".into(),
                ],
                canvas_tools: vec!["grading_qc".into(), "color_scopes".into()],
                optional: false,
                exit_gate: NodeGateRule {
                    require_grading_qc: true,
                    require_human_approval: true,
                    ..Default::default()
                },
                max_rework_cycles: 6,
            },
            WorkflowNodeDef {
                id: "finalize_look".to_string(),
                title: "7. 交付与母版 Look/.cube".to_string(),
                subtitle: "保存场景 · 沉淀可跨镜头 Show Look 预设 · 导出标准 33³ .cube 3D LUT".to_string(),
                kind: WorkflowNodeKind::FinalizeCurate,
                canvas_pos: [2240.0, 120.0],
                card_size: [295.0, 240.0],
                allowed_scope: CapabilityScope::GradingAuthor,
                suggested_tools: vec![
                    "splax_color_look_preset".into(),
                    "splax_color_lut".into(),
                    "splax_save_scene".into(),
                ],
                canvas_tools: vec!["show_look_preset".into(), "cube_lut_io".into()],
                optional: false,
                exit_gate: NodeGateRule::default(),
                max_rework_cycles: 2,
            },
            // ── Pre-placed Draggable Modular Canvas ToolCards (Unreal Canvas Style) ──
            WorkflowNodeDef {
                id: "tool_scopes_deck".to_string(),
                title: "Tool · 4-Panel Video Scopes".to_string(),
                subtitle: "Luma Waveform / RGB Parade / Vectorscope + Skin I-Line / Histogram".to_string(),
                kind: WorkflowNodeKind::ToolCard,
                canvas_pos: [760.0, 445.0],
                card_size: [305.0, 210.0],
                allowed_scope: CapabilityScope::ReadOnly,
                suggested_tools: vec!["splax_color_scopes".into()],
                canvas_tools: vec!["color_scopes".into(), "grading_qc".into()],
                optional: false,
                exit_gate: NodeGateRule::default(),
                max_rework_cycles: 0,
            },
            WorkflowNodeDef {
                id: "tool_cube_lut_deck".to_string(),
                title: "Tool · .cube 3D LUT Deck".to_string(),
                subtitle: "导入 .cube 直合 GPU 32³ LUT / 导出标准 33³ .cube / Show Look 库".to_string(),
                kind: WorkflowNodeKind::ToolCard,
                canvas_pos: [1125.0, 445.0],
                card_size: [305.0, 210.0],
                allowed_scope: CapabilityScope::GradingAuthor,
                suggested_tools: vec!["splax_color_lut".into(), "splax_color_look_preset".into()],
                canvas_tools: vec!["cube_lut_io".into(), "show_look_preset".into()],
                optional: false,
                exit_gate: NodeGateRule::default(),
                max_rework_cycles: 0,
            },
        ],
        edges: vec![
            WorkflowEdgeDef {
                from: "look_brief".into(),
                to: "color_pipeline_base".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "参考静帧批准 · 双锁几何与灯光".into(),
            },
            WorkflowEdgeDef {
                from: "color_pipeline_base".into(),
                to: "primary_balance".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "ACEScg & Before 基线就绪".into(),
            },
            WorkflowEdgeDef {
                from: "primary_balance".into(),
                to: "creative_look".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "一级示波器平衡通过".into(),
            },
            WorkflowEdgeDef {
                from: "creative_look".into(),
                to: "optical_finishing".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "进入可选光学收尾".into(),
            },
            WorkflowEdgeDef {
                from: "optical_finishing".into(),
                to: "scopes_qc_screening".into(),
                kind: WorkflowEdgeKind::Sequence,
                label: "提交审片 (或 Skip 跳过)".into(),
            },
            WorkflowEdgeDef {
                from: "scopes_qc_screening".into(),
                to: "finalize_look".into(),
                kind: WorkflowEdgeKind::OnPass,
                label: "QC + 导演签发 (Pass)".into(),
            },
            WorkflowEdgeDef {
                from: "scopes_qc_screening".into(),
                to: "primary_balance".into(),
                kind: WorkflowEdgeKind::OnFailRework,
                label: "硬 QC 不通过 → 自动返工一级校色".into(),
            },
            WorkflowEdgeDef {
                from: "look_brief".into(),
                to: "scopes_qc_screening".into(),
                kind: WorkflowEdgeKind::ArtifactFlow,
                label: "参考静帧色彩指纹".into(),
            },
            WorkflowEdgeDef {
                from: "tool_scopes_deck".into(),
                to: "primary_balance".into(),
                kind: WorkflowEdgeKind::ArtifactFlow,
                label: "实时示波器监控".into(),
            },
            WorkflowEdgeDef {
                from: "tool_cube_lut_deck".into(),
                to: "creative_look".into(),
                kind: WorkflowEdgeKind::ArtifactFlow,
                label: ".cube LUT 注入".into(),
            },
        ],
    }
}

pub fn builtin_workflow_templates() -> Vec<WorkflowDefinition> {
    vec![
        builtin_modeling_strict_template(),
        builtin_lighting_cinematic_template(),
        builtin_color_grading_di_template(),
        builtin_gameplay_feature_template(),
    ]
}

// ── Custom Template Persistence (`.splax/workflows/*.workflow.json`) ─────────

pub fn workflows_dir(workspace_root: &Path) -> PathBuf {
    workspace_root.join(".splax").join("workflows")
}

pub fn run_artifacts_dir(workspace_root: &Path, run_id: &str) -> PathBuf {
    workspace_root
        .join(".splax")
        .join("runs")
        .join(run_id)
        .join("artifacts")
}

/// Discover all available workflow templates: built-ins merged with `.splax/workflows/*.workflow.json`.
/// A custom file with the same `id` overrides the built-in template.
pub fn discover_workflow_templates(workspace_root: &Path) -> Vec<WorkflowDefinition> {
    let mut by_id: BTreeMap<String, WorkflowDefinition> = BTreeMap::new();
    for tpl in builtin_workflow_templates() {
        by_id.insert(tpl.id.clone(), tpl);
    }
    let dir = workflows_dir(workspace_root);
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let fname = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            if !fname.ends_with(".workflow.json") {
                continue;
            }
            if let Ok(text) = std::fs::read_to_string(&path) {
                if let Ok(tpl) = serde_json::from_str::<WorkflowDefinition>(&text) {
                    if tpl.validate().is_ok() {
                        by_id.insert(tpl.id.clone(), tpl);
                    }
                }
            }
        }
    }
    // Keep `modeling_strict` first for ergonomics, then alphabetical
    let mut out = Vec::new();
    if let Some(m) = by_id.remove("modeling_strict") {
        out.push(m);
    }
    out.extend(by_id.into_values());
    out
}

pub fn find_workflow_template(
    workspace_root: &Path,
    template_id: &str,
) -> Option<WorkflowDefinition> {
    discover_workflow_templates(workspace_root)
        .into_iter()
        .find(|t| t.id == template_id)
}

pub fn save_workflow_template(
    workspace_root: &Path,
    template: &WorkflowDefinition,
) -> Result<PathBuf, String> {
    template.validate()?;
    let dir = workflows_dir(workspace_root);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed creating workflows dir '{}': {e}", dir.display()))?;
    let safe_id: String = template
        .id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let path = dir.join(format!("{safe_id}.workflow.json"));
    let json = serde_json::to_string_pretty(template)
        .map_err(|e| format!("Failed serializing workflow template: {e}"))?;
    std::fs::write(&path, json)
        .map_err(|e| format!("Failed writing '{}': {e}", path.display()))?;
    Ok(path)
}

// ── Optional Reference-Image Provider Configuration (`.splax/harness_providers.json`) ─

/// Zero-TLS extensible Reference Image generator provider definition.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ImageGenProviderKind {
    /// Invoke a local command/script (placeholders `{prompt}`, `{out}`, `{ref}` are substituted).
    LocalCommand {
        program: String,
        #[serde(default)]
        args: Vec<String>,
    },
    /// Send an HTTP JSON POST to a local service (e.g. ComfyUI / local inference daemon on `127.0.0.1`).
    /// Expected JSON response may contain `{"image_path": "..."}` or `{"image_base64": "..."}`.
    LocalHttpJson {
        url: String,
        #[serde(default)]
        extra_fields: serde_json::Value,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ImageGenProvider {
    pub id: String,
    pub label: String,
    #[serde(flatten)]
    pub kind: ImageGenProviderKind,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct HarnessProvidersFile {
    #[serde(default)]
    pub image_providers: Vec<ImageGenProvider>,
}

pub fn providers_config_path(workspace_root: &Path) -> PathBuf {
    workspace_root
        .join(".splax")
        .join("harness_providers.json")
}

pub fn load_providers_config(workspace_root: &Path) -> HarnessProvidersFile {
    let path = providers_config_path(workspace_root);
    let Ok(text) = std::fs::read_to_string(&path) else {
        return HarnessProvidersFile::default();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

pub fn save_providers_config(
    workspace_root: &Path,
    cfg: &HarnessProvidersFile,
) -> Result<PathBuf, String> {
    let path = providers_config_path(workspace_root);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating dir '{}': {e}", parent.display()))?;
    }
    let json = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("Failed serializing providers config: {e}"))?;
    std::fs::write(&path, json).map_err(|e| format!("Failed writing '{}': {e}", path.display()))?;
    Ok(path)
}
