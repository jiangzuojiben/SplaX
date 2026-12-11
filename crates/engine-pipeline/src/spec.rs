//! Declarative Modeling Specification, 6-Stage Pipeline FSM, Requirement Locks & Human Spatial Pins.
//! Grounded in `arXiv:2611.01860v1` (MUSE / CIT-CAD / SceneWeaver).

use engine_scene::verifier::VerifyCheckKind;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Canonical 6-stage agentic 3D modeling lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PipelineStage {
    /// Stage 1: Parse user brief, define ModelingSpec, requirements, scale & style constraints.
    Intake,
    /// Stage 2: Coarse massing & declarative relational layout (`splax layout solve`).
    Blockout,
    /// Stage 3: Hero asset & modular geometry assembly (`ArchBuild`, `Vegetation`, `GeoForm`, `SDF+CSG`, `Voxel`).
    GeometryAssembly,
    /// Stage 4: Materials, `K.surface` textures, `S.brush` wear/decals, lighting & palette lookdev.
    LookdevSurface,
    /// Stage 5: Deterministic multi-level verification (`Geometry`/`Support`/`Clearance`/`Connectivity`/`Scale`) + multi-view VLM visual inspection + iterative repair.
    VerifyPolish,
    /// Stage 6: Final render health check, optional physics stability probe, Best-of-K selection, and recipe/lesson memory curation.
    FinalizeCurate,
}

impl PipelineStage {
    pub const ALL: [PipelineStage; 6] = [
        PipelineStage::Intake,
        PipelineStage::Blockout,
        PipelineStage::GeometryAssembly,
        PipelineStage::LookdevSurface,
        PipelineStage::VerifyPolish,
        PipelineStage::FinalizeCurate,
    ];

    pub fn index(self) -> usize {
        match self {
            PipelineStage::Intake => 0,
            PipelineStage::Blockout => 1,
            PipelineStage::GeometryAssembly => 2,
            PipelineStage::LookdevSurface => 3,
            PipelineStage::VerifyPolish => 4,
            PipelineStage::FinalizeCurate => 5,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PipelineStage::Intake => "1. Intake & Spec",
            PipelineStage::Blockout => "2. Blockout & Layout",
            PipelineStage::GeometryAssembly => "3. Geometry Assembly",
            PipelineStage::LookdevSurface => "4. Lookdev & Surface",
            PipelineStage::VerifyPolish => "5. Verify & Polish",
            PipelineStage::FinalizeCurate => "6. Finalize & Curate",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            PipelineStage::Intake => "Intake",
            PipelineStage::Blockout => "Blockout",
            PipelineStage::GeometryAssembly => "Geometry",
            PipelineStage::LookdevSurface => "Lookdev",
            PipelineStage::VerifyPolish => "Verify",
            PipelineStage::FinalizeCurate => "Finalize",
        }
    }

    pub fn next(self) -> Option<Self> {
        match self {
            PipelineStage::Intake => Some(PipelineStage::Blockout),
            PipelineStage::Blockout => Some(PipelineStage::GeometryAssembly),
            PipelineStage::GeometryAssembly => Some(PipelineStage::LookdevSurface),
            PipelineStage::LookdevSurface => Some(PipelineStage::VerifyPolish),
            PipelineStage::VerifyPolish => Some(PipelineStage::FinalizeCurate),
            PipelineStage::FinalizeCurate => None,
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "intake" | "1" => Some(Self::Intake),
            "blockout" | "layout" | "2" => Some(Self::Blockout),
            "geometry" | "geometry_assembly" | "assembly" | "3" => Some(Self::GeometryAssembly),
            "lookdev" | "lookdev_surface" | "surface" | "4" => Some(Self::LookdevSurface),
            "verify" | "verify_polish" | "polish" | "5" => Some(Self::VerifyPolish),
            "finalize" | "finalize_curate" | "curate" | "6" => Some(Self::FinalizeCurate),
            _ => None,
        }
    }
}

/// Lifecycle state of an individual modeling requirement (MUSE-style anti-regression locking).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RequirementStatus {
    Pending,
    Verified,
    Locked,
}

/// Executable deterministic predicate bound to a `FeatureContract` (`ModelingRequirement`).
/// Prevents LLM self-certification: requirements only flip from `Pending` -> `Verified` when
/// the corresponding engine sensor passes objectively.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContractPredicate {
    SceneIntegrityPass,
    VerifyScoreAtLeast { min_score: f32 },
    EntityExists { name: String },
    ScriptCheckPass,
    PlaytestZeroErrors,
    RenderHealthPass,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ModelingRequirement {
    pub id: String,
    pub description: String,
    #[serde(default)]
    pub target_entities: Vec<u64>,
    #[serde(default)]
    pub required_checks: Vec<VerifyCheckKind>,
    pub status: RequirementStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicate: Option<ContractPredicate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_evaluated_msg: Option<String>,
}

/// Canonical Harness alias for an executable feature requirement contract.
pub type FeatureContract = ModelingRequirement;
/// Canonical Harness alias for the active session specification.
pub type HarnessSpec = ModelingSpec;

/// Human-in-the-loop spatial feedback pin authored in SplaX Studio or CLI.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SpatialPinNote {
    pub id: u64,
    pub world_pos: [f32; 3],
    #[serde(default)]
    pub entity_id: Option<u64>,
    #[serde(default)]
    pub entity_name: Option<String>,
    pub note: String,
    #[serde(default)]
    pub resolved: bool,
    #[serde(default)]
    pub created_at_secs: u64,
}

/// Structured design contract shared between Human Director, Studio UI, and External Modeling Agent.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ModelingSpec {
    pub run_id: String,
    pub goal: String,
    #[serde(default = "default_style_preset")]
    pub style_preset: String,
    #[serde(default = "default_target_bounds")]
    pub target_bounds_m: [f32; 3],
    #[serde(default)]
    pub requirements: Vec<ModelingRequirement>,
    /// Human-locked EntityIds that neither the layout solver nor agent edits may move/delete.
    #[serde(default)]
    pub locked_entities: Vec<u64>,
    /// Spatial review notes pinned directly on 3D entities or world coordinates.
    #[serde(default)]
    pub human_pins: Vec<SpatialPinNote>,
}

fn default_style_preset() -> String {
    "smooth_3dgs".to_string()
}

fn default_target_bounds() -> [f32; 3] {
    [24.0, 12.0, 24.0]
}

impl ModelingSpec {
    pub fn new(run_id: impl Into<String>, goal: impl Into<String>) -> Self {
        Self {
            run_id: run_id.into(),
            goal: goal.into(),
            style_preset: default_style_preset(),
            target_bounds_m: default_target_bounds(),
            requirements: Vec::new(),
            locked_entities: Vec::new(),
            human_pins: Vec::new(),
        }
    }
}
