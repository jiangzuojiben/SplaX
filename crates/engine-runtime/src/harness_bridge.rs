//! Shared Agent Harness Bridge: Sandboxed Luau Authoring PTC over Atomic `CommandBus` Transactions
//! & Canonical Verification Check Parser.
//!
//! Used identically by Live `EngineHost` (Studio/RPC) and Offline Headless CLI/MCP so both paths
//! share 100% identical strict validation, human-lock enforcement, capability fencing, and rollback.

use crate::script_shim::{AuthoringPtcHost, PtcLimits, PtcRunOutput, run_authoring_ptc};
use engine_command::bus::{CommandBus, EngineState};
use engine_command::command::{CameraPatch, CommandSource, RenderSettingsPatch};
use engine_command::{
    CapabilityScope, ExecutionPolicy, ToolAccessMode, ToolRegistry,
    check_render_settings_patch_allowed_in_grading_scope, is_lighting_allowed_component,
    is_lighting_entity_blueprint, is_lighting_entity_in_world, is_lookdev_probe_in_world,
};
use engine_core::dirty::{DirtyFlags, DirtySet};
use engine_ecs::components::{EntityId, Name};
use engine_ecs::validation::{AgentDiagnostic, ValidationMode};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_scene::layout_solver::{SpatialConstraint, solve_spatial_constraints};
use engine_scene::verifier::{
    VerificationConfig, VerifyCheckKind, build_scene_state_graph_with_vfs, verify_scene_with_vfs,
};
use engine_vfs::Vfs;
use serde_json::{Value, json};
use std::collections::HashSet;

/// Parse a comma-separated or preset check selector (`fast`, `all`, `integrity`, `budget`, ...).
pub fn parse_verify_checks_str(checks: &str) -> Result<Vec<VerifyCheckKind>, String> {
    let raw = checks.trim().to_ascii_lowercase();
    if raw.is_empty() || raw == "fast" {
        return Ok(VerifyCheckKind::DEFAULT_FAST.to_vec());
    }
    if raw == "all" {
        return Ok(VerifyCheckKind::ALL.to_vec());
    }
    if raw == "integrity" || raw == "validate" {
        return Ok(VerifyCheckKind::INTEGRITY_ONLY.to_vec());
    }
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let kind = match tok {
            "integrity" | "scene_integrity" => VerifyCheckKind::SceneIntegrity,
            "geometry" | "geom" => VerifyCheckKind::Geometry,
            "support" | "float" => VerifyCheckKind::Support,
            "clearance" | "penetration" => VerifyCheckKind::Clearance,
            "connectivity" | "connect" => VerifyCheckKind::Connectivity,
            "scale" | "scale_proportion" => VerifyCheckKind::ScaleProportion,
            "budget" | "resource_budget" => VerifyCheckKind::ResourceBudget,
            "physics" | "physics_stability" => VerifyCheckKind::PhysicsStability,
            other => {
                return Err(format!(
                    "Unknown verify check '{other}'. Valid: fast, all, integrity, geometry, support, clearance, connectivity, scale, budget, physics"
                ));
            }
        };
        if !out.contains(&kind) {
            out.push(kind);
        }
    }
    Ok(out)
}

#[allow(dead_code)]
struct EngineStatePtcHost<'a> {
    state: &'a mut EngineState,
    vfs: Option<&'a dyn Vfs>,
    policy: &'a ExecutionPolicy,
    registry: ToolRegistry,
    dirty: DirtySet,
}

#[allow(dead_code)]
impl<'a> EngineStatePtcHost<'a> {
    fn check_write(&self, op_name: &str) -> Result<(), String> {
        if !self.policy.scope.allows(ToolAccessMode::SceneWrite) {
            let d = AgentDiagnostic::new(
                "SCOPE_DENIED",
                op_name,
                format!(
                    "PTC operation '{op_name}' requires SceneWrite, denied by active CapabilityScope {:?}.",
                    self.policy.scope
                ),
                Vec::new(),
                "Switch active scope to SceneAuthor / ScriptAuthor / FullControl or use read-only `ptc.*` queries.",
            );
            return Err(d.to_tagged_string());
        }
        Ok(())
    }

    fn check_lock(&self, op_name: &str, entity_id: u64) -> Result<(), String> {
        if !self.policy.allow_locked_override && self.policy.locked_entities.contains(&entity_id) {
            let d = AgentDiagnostic::new(
                "ENTITY_LOCKED",
                format!("{op_name}.{entity_id}"),
                format!("Entity #{entity_id} is human-locked in active Harness session; refusing '{op_name}'."),
                Vec::new(),
                "Respect human entity locks or ask the human director to unlock it in Studio -> Agent Harness.",
            );
            return Err(d.to_tagged_string());
        }
        Ok(())
    }
}

impl<'a> AuthoringPtcHost for EngineStatePtcHost<'a> {
    fn state_graph(&mut self) -> Result<Value, String> {
        let sg = build_scene_state_graph_with_vfs(&self.state.world, &mut self.state.assets, self.vfs);
        serde_json::to_value(sg).map_err(|e| e.to_string())
    }

    fn entities(&mut self, tag: Option<String>) -> Result<Value, String> {
        let list = self.state.world.list_entities(tag.as_deref());
        serde_json::to_value(list).map_err(|e| e.to_string())
    }

    fn get_entity(&mut self, id_or_name: Value) -> Result<Value, String> {
        let target_id = if let Some(n) = id_or_name.as_u64() {
            Some(EntityId(n))
        } else if let Some(s) = id_or_name.as_str() {
            if let Ok(n) = s.trim().parse::<u64>() {
                Some(EntityId(n))
            } else {
                self.state
                    .world
                    .entity_ids()
                    .iter()
                    .copied()
                    .find(|&eid| {
                        self.state
                            .world
                            .hecs_entity(eid)
                            .and_then(|e| {
                                self.state
                                    .world
                                    .ecs
                                    .get::<&Name>(e)
                                    .ok()
                                    .map(|n| n.0.eq_ignore_ascii_case(s))
                            })
                            .unwrap_or(false)
                    })
            }
        } else {
            None
        };
        let Some(eid) = target_id else {
            return Ok(Value::Null);
        };
        Ok(self
            .state
            .world
            .export_blueprint(eid)
            .and_then(|bp| serde_json::to_value(bp).ok())
            .unwrap_or(Value::Null))
    }

    fn describe(&mut self, kind: String, name: String) -> Result<Value, String> {
        self.registry
            .describe(&kind, &name)
            .map_err(|d| d.to_tagged_string())
    }

    fn verify(&mut self, checks: Option<String>) -> Result<Value, String> {
        let check_list = parse_verify_checks_str(checks.as_deref().unwrap_or("fast"))?;
        let cfg = VerificationConfig {
            checks: check_list,
            ..Default::default()
        };
        let rep = verify_scene_with_vfs(&self.state.world, &mut self.state.assets, self.vfs, &cfg);
        serde_json::to_value(rep).map_err(|e| e.to_string())
    }

    fn spawn(&mut self, blueprint: Value) -> Result<u64, String> {
        self.check_write("ptc.spawn")?;
        if self.policy.scope == CapabilityScope::GradingAuthor {
            return Err(AgentDiagnostic::new(
                "GRADING_SCOPE_ONLY_COLOR_AND_POST",
                "ptc.spawn",
                "Cannot spawn entities under GradingAuthor scope (both geometry & 3D lights are locked).",
                Vec::new(),
                "Use ptc.set_render_settings({ color = ..., post = ... }) during DI color grading.",
            )
            .to_tagged_string());
        }
        let bp: EntityBlueprint = serde_json::from_value(blueprint).map_err(|e| {
            AgentDiagnostic::new(
                "INVALID_BLUEPRINT",
                "ptc.spawn",
                format!("Invalid EntityBlueprint table: {e}"),
                Vec::new(),
                "Provide `{ name = '...', transform = { pos = {x,y,z} }, components = { ... } }`.",
            )
            .to_tagged_string()
        })?;
        if self.policy.scope == CapabilityScope::LightingAuthor && !is_lighting_entity_blueprint(&bp) {
            return Err(AgentDiagnostic::new(
                "LIGHTING_SCOPE_GEOMETRY_PROTECTED",
                "ptc.spawn",
                format!("Cannot spawn non-lighting entity '{}' under LightingAuthor scope.", bp.name),
                Vec::new(),
                "Only Light entities (directional/point/spot/rect/sky_light) or Lookdev probes (`splax_lookdev_probe`) may be spawned during lighting.",
            )
            .to_tagged_string());
        }
        let id = self
            .state
            .world
            .try_spawn_blueprint(bp, ValidationMode::Strict)
            .map_err(|d| d.to_tagged_string())?;
        self.dirty.flags |= DirtyFlags::REBAKE_SDF | DirtyFlags::UPLOAD_WORLD | DirtyFlags::REBUILD_MPM;
        self.dirty.full_asset_rebuild = true;
        self.dirty.physics_dirty = true;
        self.dirty.dirty_assets.insert(id.0);
        Ok(id.0)
    }

    fn patch(&mut self, id: u64, patch: Value, merge_components: bool) -> Result<Value, String> {
        self.check_write("ptc.patch")?;
        self.check_lock("ptc.patch", id)?;
        if self.policy.scope == CapabilityScope::GradingAuthor {
            return Err(AgentDiagnostic::new(
                "GRADING_SCOPE_ONLY_COLOR_AND_POST",
                format!("ptc.patch.{id}"),
                format!("Cannot patch entity #{id} under GradingAuthor scope (both geometry & 3D lights are locked)."),
                Vec::new(),
                "Use ptc.set_render_settings({ color = ..., post = ... }) during DI color grading.",
            )
            .to_tagged_string());
        }
        let mut p: EntityPatch = serde_json::from_value(patch).map_err(|e| {
            AgentDiagnostic::new(
                "INVALID_PATCH",
                format!("ptc.patch.{id}"),
                format!("Invalid EntityPatch table: {e}"),
                Vec::new(),
                "Provide `{ name?, active?, transform?, components = { <comp_id> = { ... } } }`.",
            )
            .to_tagged_string()
        })?;
        p.merge_components = merge_components;
        if self.policy.scope == CapabilityScope::LightingAuthor {
            if !is_lighting_entity_in_world(&self.state.world, EntityId(id)) {
                return Err(AgentDiagnostic::new(
                    "LIGHTING_SCOPE_GEOMETRY_PROTECTED",
                    format!("ptc.patch.{id}"),
                    format!("Cannot patch non-lighting geometry entity #{id} under LightingAuthor scope."),
                    Vec::new(),
                    "Only Light entities and tagged Lookdev probes may be modified during lighting.",
                )
                .to_tagged_string());
            }
            let is_probe = is_lookdev_probe_in_world(&self.state.world, EntityId(id));
            for k in p.components.keys() {
                if !is_lighting_allowed_component(k) && !(is_probe && (k == "sdf" || k == "material")) {
                    return Err(AgentDiagnostic::new(
                        "LIGHTING_SCOPE_GEOMETRY_PROTECTED",
                        format!("ptc.patch.{id}.{k}"),
                        format!("Cannot attach non-lighting component '{k}' under LightingAuthor scope."),
                        Vec::new(),
                        "Attach only Light components under LightingAuthor scope.",
                    )
                    .to_tagged_string());
                }
            }
        }
        self.state
            .world
            .try_patch_entity_with_mode(EntityId(id), p, ValidationMode::Strict)
            .map_err(|d| d.to_tagged_string())?;
        self.dirty.flags |= DirtyFlags::REBAKE_SDF | DirtyFlags::UPLOAD_WORLD | DirtyFlags::TRANSFORMS;
        self.dirty.full_asset_rebuild = true;
        self.dirty.dirty_assets.insert(id);
        Ok(json!({ "ok": true, "id": id }))
    }

    fn delete(&mut self, id: u64) -> Result<bool, String> {
        self.check_write("ptc.delete")?;
        self.check_lock("ptc.delete", id)?;
        if self.policy.scope == CapabilityScope::GradingAuthor {
            return Err(AgentDiagnostic::new(
                "GRADING_SCOPE_ONLY_COLOR_AND_POST",
                format!("ptc.delete.{id}"),
                format!("Cannot delete entity #{id} under GradingAuthor scope (both geometry & 3D lights are locked)."),
                Vec::new(),
                "Use ptc.set_render_settings({ color = ..., post = ... }) during DI color grading.",
            )
            .to_tagged_string());
        }
        if self.policy.scope == CapabilityScope::LightingAuthor
            && !is_lighting_entity_in_world(&self.state.world, EntityId(id))
        {
            return Err(AgentDiagnostic::new(
                "LIGHTING_SCOPE_GEOMETRY_PROTECTED",
                format!("ptc.delete.{id}"),
                format!("Cannot delete non-lighting geometry entity #{id} under LightingAuthor scope."),
                Vec::new(),
                "Only Light entities and Lookdev probes may be deleted during lighting.",
            )
            .to_tagged_string());
        }
        let existed = self.state.world.despawn(EntityId(id)).is_some();
        if existed {
            self.dirty.flags |= DirtyFlags::REBAKE_SDF | DirtyFlags::UPLOAD_WORLD | DirtyFlags::REBUILD_MPM;
            self.dirty.full_asset_rebuild = true;
            self.dirty.physics_dirty = true;
        }
        Ok(existed)
    }

    fn layout_solve(&mut self, constraints: Value, iterations: Option<usize>) -> Result<Value, String> {
        self.check_write("ptc.layout_solve")?;
        if self.policy.scope == CapabilityScope::GradingAuthor {
            return Err(AgentDiagnostic::new(
                "GRADING_SCOPE_ONLY_COLOR_AND_POST",
                "ptc.layout_solve",
                "Cannot run layout_solve under GradingAuthor scope (geometry & 3D lights are locked).",
                Vec::new(),
                "Use ptc.set_render_settings({ color = ..., post = ... }) during DI color grading.",
            )
            .to_tagged_string());
        }
        if self.policy.scope == CapabilityScope::LightingAuthor {
            return Err(AgentDiagnostic::new(
                "LIGHTING_SCOPE_GEOMETRY_PROTECTED",
                "ptc.layout_solve",
                "Cannot run spatial layout_solve under LightingAuthor scope (modeled geometry is protected).",
                Vec::new(),
                "Adjust Light transforms directly with ptc.patch instead of moving geometry.",
            )
            .to_tagged_string());
        }
        let parsed: Vec<SpatialConstraint> = serde_json::from_value(constraints).map_err(|e| {
            AgentDiagnostic::new(
                "INVALID_CONSTRAINTS",
                "ptc.layout_solve",
                format!("Invalid SpatialConstraint array: {e}"),
                Vec::new(),
                "Call ptc.describe('constraint', 'SpatialConstraint') to inspect exact constraint variants.",
            )
            .to_tagged_string()
        })?;
        let locked: HashSet<EntityId> = self
            .policy
            .locked_entities
            .iter()
            .copied()
            .map(EntityId)
            .collect();
        let out = solve_spatial_constraints(
            &self.state.world,
            &mut self.state.assets,
            &parsed,
            &locked,
            iterations.unwrap_or(8).clamp(1, 32),
        );
        let mut applied = 0usize;
        for (eid, patch) in out.patches {
            self.state
                .world
                .try_patch_entity_with_mode(eid, patch, ValidationMode::Strict)
                .map_err(|d| d.to_tagged_string())?;
            self.dirty.flags |= DirtyFlags::TRANSFORMS | DirtyFlags::SYNC_INSTANCES;
            self.dirty.dirty_instances.insert(eid.0);
            applied += 1;
        }
        Ok(json!({
            "applied_patches": applied,
            "report": out.report,
        }))
    }

    fn set_camera(&mut self, patch: Value) -> Result<bool, String> {
        self.check_write("ptc.set_camera")?;
        let cp: CameraPatch = serde_json::from_value(patch).map_err(|e| {
            AgentDiagnostic::new(
                "INVALID_CAMERA_PATCH",
                "ptc.set_camera",
                format!("Invalid CameraPatch: {e}"),
                Vec::new(),
                "Call ptc.describe('schema', 'camera') to inspect CameraPatch fields.",
            )
            .to_tagged_string()
        })?;
        cp.apply_to(&mut self.state.camera);
        Ok(true)
    }

    fn set_render_settings(&mut self, patch: Value) -> Result<bool, String> {
        self.check_write("ptc.set_render_settings")?;
        let rp: RenderSettingsPatch = serde_json::from_value(patch).map_err(|e| {
            AgentDiagnostic::new(
                "INVALID_RENDER_SETTINGS",
                "ptc.set_render_settings",
                format!("Invalid RenderSettingsPatch: {e}"),
                Vec::new(),
                "Call ptc.describe('schema', 'settings') to inspect RenderSettingsPatch fields.",
            )
            .to_tagged_string()
        })?;
        if self.policy.scope == CapabilityScope::GradingAuthor {
            check_render_settings_patch_allowed_in_grading_scope(&rp, "ptc.set_render_settings")
                .map_err(|d| d.to_tagged_string())?;
        }
        let d = rp.apply_to(&mut self.state.settings);
        self.dirty.flags |= d;
        Ok(true)
    }
}

/// Execute a Sandboxed Luau Authoring PTC script inside ONE atomic `CommandBus` snapshot transaction.
/// On any Luau error, strict validation failure, lock violation, or `policy.dry_run == true`,
/// rolls back the entire `EngineState` cleanly with zero side effects!
pub fn execute_ptc_on_state(
    bus: &mut CommandBus,
    state: &mut EngineState,
    vfs: Option<&dyn Vfs>,
    policy: &ExecutionPolicy,
    script: &str,
    limits: PtcLimits,
) -> Result<(PtcRunOutput, DirtyFlags), String> {
    if !policy.scope.allows(ToolAccessMode::ScriptExec)
        && policy.scope != CapabilityScope::LightingAuthor
        && policy.scope != CapabilityScope::GradingAuthor
    {
        let d = AgentDiagnostic::new(
            "SCOPE_DENIED",
            "splax_ptc_luau",
            format!(
                "Luau Authoring PTC requires ScriptExec capability, denied by active CapabilityScope {:?}.",
                policy.scope
            ),
            Vec::new(),
            "Switch active scope to ScriptAuthor or FullControl in Studio -> Agent Harness.",
        );
        return Err(d.to_tagged_string());
    }
    let reg = ToolRegistry::builtin();
    bus.run_atomic_transaction(
        state,
        CommandSource::Ptc,
        "Luau Authoring PTC",
        policy.dry_run,
        |st| {
            let mut host = EngineStatePtcHost {
                state: st,
                vfs,
                policy,
                registry: reg,
                dirty: DirtySet::default(),
            };
            let out = run_authoring_ptc(script, &mut host, limits)?;
            let tx_dirty = host.dirty;
            Ok((out, tx_dirty))
        },
    )
}
