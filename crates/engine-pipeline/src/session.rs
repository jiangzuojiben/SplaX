//! Stateful Pipeline Harness: Stage Persistence, Requirement-Lock Regression Guard,
//! Human Entity Locks, Spatial Pins & Best-of-K Candidate Branch Selection.

use crate::spec::{
    ContractPredicate, ModelingRequirement, ModelingSpec, PipelineStage, RequirementStatus,
    SpatialPinNote,
};
use crate::workflow::{WorkflowDefinition, WorkflowRun};
use engine_command::{CapabilityScope, ExecutionPolicy};
use engine_ecs::components::Name;
use engine_ecs::validation::ValidationMode;
use engine_ecs::world::GameWorld;
use engine_scene::verifier::{VerificationReport, VerifyCheckKind, VerifySeverity};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct StageSnapshot {
    pub stage: PipelineStage,
    pub checkpoint_name: String,
    pub score: f32,
    pub passed: bool,
    pub error_count: usize,
    pub warning_count: usize,
    pub timestamp_secs: u64,
    #[serde(default)]
    pub render_path: Option<String>,
    #[serde(default)]
    pub note: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CandidateBranch {
    pub name: String,
    pub base_checkpoint: String,
    pub score: f32,
    pub passed: bool,
    #[serde(default)]
    pub render_path: Option<String>,
    #[serde(default)]
    pub selected: bool,
    #[serde(default)]
    pub note: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct RegressionGuardOutcome {
    pub regressed: bool,
    pub score_delta: f32,
    pub violated_locked_entities: Vec<u64>,
    pub violated_locked_requirements: Vec<String>,
    pub recommended_rollback_checkpoint: Option<String>,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
struct ActiveRunPointer {
    pub run_id: String,
    pub session_file: String,
}

/// Persistent state of an active or historical SplaX Agent Harness session.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct PipelineSession {
    pub version: u32,
    pub current_stage: PipelineStage,
    pub spec: ModelingSpec,
    #[serde(default)]
    pub default_scope: CapabilityScope,
    #[serde(default)]
    pub history: Vec<StageSnapshot>,
    #[serde(default)]
    pub branches: Vec<CandidateBranch>,
    #[serde(default)]
    pub last_report: Option<VerificationReport>,
    #[serde(default)]
    pub best_verified_score: f32,
    #[serde(default)]
    pub best_verified_checkpoint: Option<String>,
    #[serde(default)]
    pub next_pin_id: u64,
    /// Optional declarative extensible Workflow run (e.g. `modeling_strict` or custom `.workflow.json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflow: Option<WorkflowRun>,
    pub updated_at_secs: u64,
}

/// Canonical Harness alias for `PipelineSession`.
pub type HarnessSession = PipelineSession;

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

impl PipelineSession {
    pub fn new(run_id: impl Into<String>, goal: impl Into<String>) -> Self {
        let now = unix_now_secs();
        Self {
            version: 1,
            current_stage: PipelineStage::Intake,
            spec: ModelingSpec::new(run_id, goal),
            default_scope: CapabilityScope::FullControl,
            history: Vec::new(),
            branches: Vec::new(),
            last_report: None,
            best_verified_score: 0.0,
            best_verified_checkpoint: None,
            next_pin_id: 1,
            workflow: None,
            updated_at_secs: now,
        }
    }

    /// Create a new HarnessSession initialized with a declarative extensible `WorkflowDefinition`.
    pub fn new_with_workflow(
        run_id: impl Into<String>,
        goal: impl Into<String>,
        template: WorkflowDefinition,
    ) -> Self {
        let mut sess = Self::new(run_id, goal);
        sess.workflow = Some(WorkflowRun::new(template));
        sess
    }

    /// Compute the effective `CapabilityScope` combining session `default_scope`,
    /// active strict `WorkflowRun` stage gate, and caller-requested scope.
    pub fn effective_scope(&self, requested: CapabilityScope) -> CapabilityScope {
        let base = self.default_scope.intersect(requested);
        if let Some(ref wf) = self.workflow {
            base.intersect(wf.effective_scope())
        } else {
            base
        }
    }

    /// Build a `CommandBus` `ExecutionPolicy` enforcing this session's human entity locks,
    /// active strict Workflow stage scope, and caller scope.
    pub fn to_execution_policy(&self, scope: CapabilityScope, dry_run: bool) -> ExecutionPolicy {
        let locked: HashSet<u64> = self.spec.locked_entities.iter().copied().collect();
        ExecutionPolicy {
            validation: ValidationMode::Strict,
            scope: self.effective_scope(scope),
            locked_entities: locked,
            allow_locked_override: false,
            dry_run,
        }
    }

    pub fn add_contract(
        &mut self,
        id: impl Into<String>,
        description: impl Into<String>,
        predicate: ContractPredicate,
    ) {
        self.spec.requirements.push(ModelingRequirement {
            id: id.into(),
            description: description.into(),
            target_entities: Vec::new(),
            required_checks: Vec::new(),
            status: RequirementStatus::Pending,
            predicate: Some(predicate),
            last_evaluated_msg: None,
        });
        self.touch();
    }

    /// Objectively evaluate all executable `FeatureContract` predicates against deterministic sensors.
    /// Returns the number of contracts currently satisfied (`Verified` or `Locked`).
    pub fn evaluate_contracts(
        &mut self,
        world: &GameWorld,
        report: Option<&VerificationReport>,
        script_ok: Option<bool>,
        playtest_ok: Option<bool>,
        render_healthy: Option<bool>,
    ) -> usize {
        let mut passed_count = 0usize;
        for req in &mut self.spec.requirements {
            let Some(ref pred) = req.predicate else {
                if req.status != RequirementStatus::Pending {
                    passed_count += 1;
                }
                continue;
            };
            let (ok, msg) = match pred {
                ContractPredicate::SceneIntegrityPass => match report {
                    Some(rep) => {
                        let has_err = rep.issues.iter().any(|i| {
                            i.kind == VerifyCheckKind::SceneIntegrity
                                && i.severity == VerifySeverity::Error
                        });
                        if !has_err {
                            (true, "SceneIntegrity: 0 errors".to_string())
                        } else {
                            (false, "SceneIntegrity failed with errors".to_string())
                        }
                    }
                    None => (false, "SceneIntegrity sensor not yet run".to_string()),
                },
                ContractPredicate::VerifyScoreAtLeast { min_score } => match report {
                    Some(rep) if rep.passed && rep.score >= *min_score => {
                        (true, format!("Score {:.1} >= {:.1}", rep.score, min_score))
                    }
                    Some(rep) => (
                        false,
                        format!("Score {:.1} / passed={} (need >= {:.1})", rep.score, rep.passed, min_score),
                    ),
                    None => (false, "Verifier sensor not yet run".to_string()),
                },
                ContractPredicate::EntityExists { name } => {
                    let exists = world.entity_ids().iter().any(|&eid| {
                        world
                            .hecs_entity(eid)
                            .and_then(|e| world.ecs.get::<&Name>(e).ok().map(|n| n.0 == *name))
                            .unwrap_or(false)
                    });
                    if exists {
                        (true, format!("Entity '{name}' present"))
                    } else {
                        (false, format!("Entity '{name}' missing"))
                    }
                }
                ContractPredicate::ScriptCheckPass => match script_ok {
                    Some(true) => (true, "Luau script check passed".to_string()),
                    Some(false) => (false, "Luau script check failed".to_string()),
                    None => (false, "Script check not yet run".to_string()),
                },
                ContractPredicate::PlaytestZeroErrors => match playtest_ok {
                    Some(true) => (true, "Headless playtest passed with 0 errors".to_string()),
                    Some(false) => (false, "Headless playtest reported errors".to_string()),
                    None => (false, "Headless playtest not yet run".to_string()),
                },
                ContractPredicate::RenderHealthPass => match render_healthy {
                    Some(true) => (true, "RenderHealth passed (0 NaN/Inf)".to_string()),
                    Some(false) => (false, "RenderHealth failed".to_string()),
                    None => (false, "RenderHealth sensor not yet run".to_string()),
                },
            };
            req.last_evaluated_msg = Some(msg);
            if ok {
                if req.status == RequirementStatus::Pending {
                    req.status = RequirementStatus::Verified;
                }
                passed_count += 1;
            } else if req.status == RequirementStatus::Verified {
                req.status = RequirementStatus::Pending;
            }
        }
        self.touch();
        passed_count
    }

    pub fn add_requirement(
        &mut self,
        id: impl Into<String>,
        description: impl Into<String>,
        target_entities: Vec<u64>,
    ) {
        self.spec.requirements.push(ModelingRequirement {
            id: id.into(),
            description: description.into(),
            target_entities,
            required_checks: Vec::new(),
            status: RequirementStatus::Pending,
            predicate: None,
            last_evaluated_msg: None,
        });
        self.touch();
    }

    pub fn set_requirement_status(&mut self, req_id: &str, status: RequirementStatus) -> bool {
        if let Some(req) = self.spec.requirements.iter_mut().find(|r| r.id == req_id) {
            req.status = status;
            self.touch();
            true
        } else {
            false
        }
    }

    pub fn advance_stage(&mut self, target: Option<PipelineStage>) -> PipelineStage {
        if let Some(st) = target {
            self.current_stage = st;
        } else if let Some(next) = self.current_stage.next() {
            self.current_stage = next;
        }
        self.touch();
        self.current_stage
    }

    pub fn lock_entity(&mut self, entity_id: u64) -> bool {
        if !self.spec.locked_entities.contains(&entity_id) {
            self.spec.locked_entities.push(entity_id);
            self.spec.locked_entities.sort_unstable();
            self.touch();
            true
        } else {
            false
        }
    }

    pub fn unlock_entity(&mut self, entity_id: u64) -> bool {
        let before = self.spec.locked_entities.len();
        self.spec.locked_entities.retain(|&id| id != entity_id);
        let changed = self.spec.locked_entities.len() != before;
        if changed {
            self.touch();
        }
        changed
    }

    pub fn is_entity_locked(&self, entity_id: u64) -> bool {
        self.spec.locked_entities.contains(&entity_id)
    }

    pub fn add_spatial_pin(
        &mut self,
        world_pos: [f32; 3],
        entity_id: Option<u64>,
        entity_name: Option<String>,
        note: impl Into<String>,
    ) -> SpatialPinNote {
        let pin = SpatialPinNote {
            id: self.next_pin_id,
            world_pos,
            entity_id,
            entity_name,
            note: note.into(),
            resolved: false,
            created_at_secs: unix_now_secs(),
        };
        self.next_pin_id += 1;
        self.spec.human_pins.push(pin.clone());
        self.touch();
        pin
    }

    pub fn resolve_spatial_pin(&mut self, pin_id: u64, resolved: bool) -> bool {
        if let Some(p) = self.spec.human_pins.iter_mut().find(|p| p.id == pin_id) {
            p.resolved = resolved;
            self.touch();
            true
        } else {
            false
        }
    }

    /// Record a verification report, advance any satisfied requirements, update best checkpoint,
    /// and check MUSE-style anti-regression locks (flagging if rollback is recommended).
    pub fn record_verification_and_guard(
        &mut self,
        checkpoint_name: impl Into<String>,
        report: VerificationReport,
        render_path: Option<String>,
        note: impl Into<String>,
        max_score_regression: f32,
    ) -> RegressionGuardOutcome {
        let ckpt = checkpoint_name.into();
        let mut violated_locked_entities = Vec::new();
        let mut violated_locked_requirements = Vec::new();

        for issue in &report.issues {
            if issue.severity != VerifySeverity::Error {
                continue;
            }
            for &eid in &issue.entity_ids {
                if self.spec.locked_entities.contains(&eid) && !violated_locked_entities.contains(&eid) {
                    violated_locked_entities.push(eid);
                }
                for req in &self.spec.requirements {
                    if req.status == RequirementStatus::Locked
                        && req.target_entities.contains(&eid)
                        && !violated_locked_requirements.contains(&req.id)
                    {
                        violated_locked_requirements.push(req.id.clone());
                    }
                }
            }
        }

        let prev_best = self.best_verified_score;
        let prev_ckpt = self.best_verified_checkpoint.clone();
        let score_delta = report.score - prev_best;
        let score_regressed = prev_ckpt.is_some() && (prev_best - report.score) > max_score_regression.max(0.0);
        let regressed = score_regressed
            || !violated_locked_entities.is_empty()
            || !violated_locked_requirements.is_empty();

        // Auto-promote Pending requirements whose target entities have zero errors
        for req in &mut self.spec.requirements {
            if req.status == RequirementStatus::Pending && !req.target_entities.is_empty() {
                let has_err = report.issues.iter().any(|i| {
                    i.severity == VerifySeverity::Error
                        && i.entity_ids
                            .iter()
                            .any(|eid| req.target_entities.contains(eid))
                });
                if !has_err {
                    req.status = RequirementStatus::Verified;
                }
            }
        }

        let snap = StageSnapshot {
            stage: self.current_stage,
            checkpoint_name: ckpt.clone(),
            score: report.score,
            passed: report.passed,
            error_count: report.error_count,
            warning_count: report.warning_count,
            timestamp_secs: unix_now_secs(),
            render_path,
            note: note.into(),
        };
        self.history.push(snap);

        if !regressed && report.score >= self.best_verified_score {
            self.best_verified_score = report.score;
            self.best_verified_checkpoint = Some(ckpt);
        }
        self.last_report = Some(report);
        self.touch();

        let recommended_rollback_checkpoint = if regressed { prev_ckpt } else { None };
        let message = if regressed {
            format!(
                "REGRESSION DETECTED (delta={score_delta:+.1}, locked_entities={:?}, locked_reqs={:?}); rollback to {:?} recommended",
                violated_locked_entities, violated_locked_requirements, recommended_rollback_checkpoint
            )
        } else {
            format!(
                "Verification recorded cleanly (score={:.1}, best={:.1})",
                self.last_report.as_ref().map(|r| r.score).unwrap_or(0.0),
                self.best_verified_score
            )
        };

        RegressionGuardOutcome {
            regressed,
            score_delta,
            violated_locked_entities,
            violated_locked_requirements,
            recommended_rollback_checkpoint,
            message,
        }
    }

    /// Register or update a Best-of-K candidate branch (e.g., `cand_a`, `cand_b`, `cand_c`).
    pub fn record_branch(
        &mut self,
        name: impl Into<String>,
        base_checkpoint: impl Into<String>,
        score: f32,
        passed: bool,
        render_path: Option<String>,
        note: impl Into<String>,
    ) {
        let name = name.into();
        let entry = CandidateBranch {
            name: name.clone(),
            base_checkpoint: base_checkpoint.into(),
            score,
            passed,
            render_path,
            selected: false,
            note: note.into(),
        };
        if let Some(existing) = self.branches.iter_mut().find(|b| b.name == name) {
            *existing = entry;
        } else {
            self.branches.push(entry);
        }
        self.touch();
    }

    /// Select the winning candidate branch (preferring `passed == true`, then highest `score`).
    pub fn select_best_branch(&mut self) -> Option<CandidateBranch> {
        let best_idx = self
            .branches
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                a.passed
                    .cmp(&b.passed)
                    .then_with(|| a.score.total_cmp(&b.score))
            })
            .map(|(idx, _)| idx)?;
        for (i, b) in self.branches.iter_mut().enumerate() {
            b.selected = i == best_idx;
        }
        self.touch();
        Some(self.branches[best_idx].clone())
    }

    fn touch(&mut self) {
        self.updated_at_secs = unix_now_secs();
    }

    // ── Filesystem Persistence (native only) ────────────────────────────────

    pub fn runs_dir(workspace_root: &Path) -> PathBuf {
        workspace_root.join(".splax").join("runs")
    }

    pub fn session_path(workspace_root: &Path, run_id: &str) -> PathBuf {
        Self::runs_dir(workspace_root).join(run_id).join("session.json")
    }

    pub fn active_pointer_path(workspace_root: &Path) -> PathBuf {
        Self::runs_dir(workspace_root).join("active.json")
    }

    pub fn save_to_workspace(&self, workspace_root: &Path, set_active: bool) -> Result<PathBuf, String> {
        let path = Self::session_path(workspace_root, &self.spec.run_id);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating pipeline dir '{}': {e}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed serializing PipelineSession: {e}"))?;
        std::fs::write(&path, json)
            .map_err(|e| format!("Failed writing '{}': {e}", path.display()))?;
        if set_active {
            let ptr = ActiveRunPointer {
                run_id: self.spec.run_id.clone(),
                session_file: path.display().to_string(),
            };
            let ptr_path = Self::active_pointer_path(workspace_root);
            let ptr_json = serde_json::to_string_pretty(&ptr)
                .map_err(|e| format!("Failed serializing active.json: {e}"))?;
            std::fs::write(&ptr_path, ptr_json)
                .map_err(|e| format!("Failed writing '{}': {e}", ptr_path.display()))?;
        }
        Ok(path)
    }

    pub fn load_by_id(workspace_root: &Path, run_id: &str) -> Result<Self, String> {
        let path = Self::session_path(workspace_root, run_id);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("Failed reading '{}': {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("Failed parsing '{}': {e}", path.display()))
    }

    pub fn load_active(workspace_root: &Path) -> Result<Option<Self>, String> {
        let ptr_path = Self::active_pointer_path(workspace_root);
        if !ptr_path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&ptr_path)
            .map_err(|e| format!("Failed reading '{}': {e}", ptr_path.display()))?;
        let ptr: ActiveRunPointer = serde_json::from_str(&text)
            .map_err(|e| format!("Failed parsing '{}': {e}", ptr_path.display()))?;
        Self::load_by_id(workspace_root, &ptr.run_id).map(Some)
    }
}
