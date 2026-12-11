//! Sandboxed Luau Authoring PTC (Programmatic Tool Calling) Runtime (`L2.5 engine-script`).
//!
//! Lets external Coding / 3D / Gameplay Agents orchestrate multi-step queries, loops,
//! procedural math, strict-validated entity spawns/patches, layout solving, and verification
//! inside ONE atomic `CommandBus` transaction — dramatically reducing tool round-trips and
//! filtering dense scene payloads at the source before returning a compact JSON summary.
//!
//! Zero reverse coupling: communicates with L3 `engine-runtime` / L4 `apps/cli` strictly via
//! the pure-JSON `AuthoringPtcHost` trait.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Safety quotas enforced on every Sandboxed Luau Authoring PTC execution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PtcLimits {
    pub memory_limit_bytes: usize,
    pub instruction_budget: usize,
    pub max_spawns: usize,
}

impl Default for PtcLimits {
    fn default() -> Self {
        Self {
            memory_limit_bytes: 16 * 1024 * 1024,
            instruction_budget: 500_000,
            max_spawns: 256,
        }
    }
}

impl PtcLimits {
    pub fn clamped(mut self) -> Self {
        self.memory_limit_bytes = self.memory_limit_bytes.clamp(1024 * 1024, 64 * 1024 * 1024);
        self.instruction_budget = self.instruction_budget.clamp(1_000, 2_000_000);
        self.max_spawns = self.max_spawns.clamp(1, 500);
        self
    }
}

/// Summary returned to the Agent after a successful (or dry-run) Luau PTC transaction.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PtcRunOutput {
    pub return_value: Value,
    pub logs: Vec<String>,
    pub ops_executed: usize,
    pub spawned_ids: Vec<u64>,
    pub patched_ids: Vec<u64>,
    pub deleted_ids: Vec<u64>,
    pub instructions_used: usize,
}

/// Pure-JSON host bridge implemented by `engine-runtime` (Live Studio/RPC) and `apps/cli` (Offline MCP/CLI).
pub trait AuthoringPtcHost {
    fn state_graph(&mut self) -> Result<Value, String>;
    fn entities(&mut self, tag: Option<String>) -> Result<Value, String>;
    fn get_entity(&mut self, id_or_name: Value) -> Result<Value, String>;
    fn describe(&mut self, kind: String, name: String) -> Result<Value, String>;
    fn verify(&mut self, checks: Option<String>) -> Result<Value, String>;
    fn spawn(&mut self, blueprint: Value) -> Result<u64, String>;
    fn patch(&mut self, id: u64, patch: Value, merge_components: bool) -> Result<Value, String>;
    fn delete(&mut self, id: u64) -> Result<bool, String>;
    fn layout_solve(&mut self, constraints: Value, iterations: Option<usize>) -> Result<Value, String>;
    fn set_camera(&mut self, patch: Value) -> Result<bool, String>;
    fn set_render_settings(&mut self, patch: Value) -> Result<bool, String>;
}

#[cfg(feature = "mlua-native")]
pub fn run_authoring_ptc(
    script: &str,
    host: &mut dyn AuthoringPtcHost,
    limits: PtcLimits,
) -> Result<PtcRunOutput, String> {
    use engine_ecs::validation::AgentDiagnostic;
    use mlua::{Error as LuaError, Lua, LuaOptions, LuaSerdeExt, StdLib, Value as LuaVal, VmState};
    use std::cell::RefCell;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let limits = limits.clamped();
    let lua = Lua::new_with(StdLib::ALL_SAFE, LuaOptions::default())
        .map_err(|e| format!("Failed creating Luau PTC VM: {e}"))?;
    let _ = lua.set_memory_limit(limits.memory_limit_bytes);
    for forbidden in ["io", "os", "dofile", "loadfile", "load", "require"] {
        let _ = lua.globals().set(forbidden, LuaVal::Nil);
    }
    lua.sandbox(true)
        .map_err(|e| format!("Failed enabling Luau PTC sandbox: {e}"))?;

    let counter = Arc::new(AtomicUsize::new(0));
    let counter_hook = counter.clone();
    let max_instr = limits.instruction_budget;
    lua.set_interrupt(move |_| {
        let n = counter_hook.fetch_add(1, Ordering::Relaxed) + 1;
        if n > max_instr {
            Err(LuaError::RuntimeError(format!(
                "PTC instruction budget exceeded ({max_instr} interrupts)"
            )))
        } else {
            Ok(VmState::Continue)
        }
    });

    let host_cell = RefCell::new(host);
    let logs = RefCell::new(Vec::<String>::new());
    let spawned_ids = RefCell::new(Vec::<u64>::new());
    let patched_ids = RefCell::new(Vec::<u64>::new());
    let deleted_ids = RefCell::new(Vec::<u64>::new());
    let ops_executed = RefCell::new(0usize);
    let last_host_diag = RefCell::new(Option::<AgentDiagnostic>::None);

    let capture_err = |err_str: String, diag_slot: &RefCell<Option<AgentDiagnostic>>| -> LuaError {
        if let Some(d) = AgentDiagnostic::parse_tagged_str(&err_str) {
            *diag_slot.borrow_mut() = Some(d.clone());
            LuaError::RuntimeError(d.to_string())
        } else {
            LuaError::RuntimeError(err_str)
        }
    };

    let ret_json: Result<Value, LuaError> = lua.scope(|scope| {
        let ptc = lua.create_table()?;

        // ptc.state_graph()
        ptc.set(
            "state_graph",
            scope.create_function(|lua, ()| {
                *ops_executed.borrow_mut() += 1;
                let res = host_cell
                    .borrow_mut()
                    .state_graph()
                    .map_err(|e| capture_err(e, &last_host_diag))?;
                lua.to_value(&res)
            })?,
        )?;

        // ptc.entities(tag?)
        ptc.set(
            "entities",
            scope.create_function(|lua, tag: Option<String>| {
                *ops_executed.borrow_mut() += 1;
                let res = host_cell
                    .borrow_mut()
                    .entities(tag)
                    .map_err(|e| capture_err(e, &last_host_diag))?;
                lua.to_value(&res)
            })?,
        )?;

        // ptc.get(id_or_name)
        ptc.set(
            "get",
            scope.create_function(|lua, key: LuaVal| {
                *ops_executed.borrow_mut() += 1;
                let jv: Value = lua.from_value(key)?;
                let res = host_cell
                    .borrow_mut()
                    .get_entity(jv)
                    .map_err(|e| capture_err(e, &last_host_diag))?;
                lua.to_value(&res)
            })?,
        )?;

        // ptc.describe(kind, name)
        ptc.set(
            "describe",
            scope.create_function(|lua, (kind, name): (String, String)| {
                *ops_executed.borrow_mut() += 1;
                let res = host_cell
                    .borrow_mut()
                    .describe(kind, name)
                    .map_err(|e| capture_err(e, &last_host_diag))?;
                lua.to_value(&res)
            })?,
        )?;

        // ptc.verify(checks?)
        ptc.set(
            "verify",
            scope.create_function(|lua, checks: Option<String>| {
                *ops_executed.borrow_mut() += 1;
                let res = host_cell
                    .borrow_mut()
                    .verify(checks)
                    .map_err(|e| capture_err(e, &last_host_diag))?;
                lua.to_value(&res)
            })?,
        )?;

        // ptc.spawn(blueprint) -> entity_id
        ptc.set(
            "spawn",
            scope.create_function(|lua, bp_val: LuaVal| {
                if spawned_ids.borrow().len() >= limits.max_spawns {
                    let d = AgentDiagnostic::new(
                        "PTC_QUOTA_EXCEEDED",
                        "ptc.spawn",
                        format!(
                            "Exceeded max_spawns quota ({}) in a single PTC transaction.",
                            limits.max_spawns
                        ),
                        Vec::new(),
                        "Batch fewer entities or increase max_spawns (up to 500).",
                    );
                    *last_host_diag.borrow_mut() = Some(d.clone());
                    return Err(LuaError::RuntimeError(d.to_string()));
                }
                *ops_executed.borrow_mut() += 1;
                let bp: Value = lua.from_value(bp_val)?;
                let id = host_cell
                    .borrow_mut()
                    .spawn(bp)
                    .map_err(|e| capture_err(e, &last_host_diag))?;
                spawned_ids.borrow_mut().push(id);
                Ok(id)
            })?,
        )?;

        // ptc.patch(id, patch, merge_components?) -> receipt
        ptc.set(
            "patch",
            scope.create_function(|lua, (id, patch_val, merge_opt): (u64, LuaVal, Option<bool>)| {
                *ops_executed.borrow_mut() += 1;
                let patch: Value = lua.from_value(patch_val)?;
                let merge = merge_opt.unwrap_or(true);
                let res = host_cell
                    .borrow_mut()
                    .patch(id, patch, merge)
                    .map_err(|e| capture_err(e, &last_host_diag))?;
                patched_ids.borrow_mut().push(id);
                lua.to_value(&res)
            })?,
        )?;

        // ptc.delete(id) -> bool
        ptc.set(
            "delete",
            scope.create_function(|_, id: u64| {
                *ops_executed.borrow_mut() += 1;
                let ok = host_cell
                    .borrow_mut()
                    .delete(id)
                    .map_err(|e| capture_err(e, &last_host_diag))?;
                deleted_ids.borrow_mut().push(id);
                Ok(ok)
            })?,
        )?;

        // ptc.layout_solve(constraints, iterations?)
        ptc.set(
            "layout_solve",
            scope.create_function(|lua, (constraints_val, iterations): (LuaVal, Option<usize>)| {
                *ops_executed.borrow_mut() += 1;
                let constraints: Value = lua.from_value(constraints_val)?;
                let res = host_cell
                    .borrow_mut()
                    .layout_solve(constraints, iterations)
                    .map_err(|e| capture_err(e, &last_host_diag))?;
                lua.to_value(&res)
            })?,
        )?;

        // ptc.set_camera(patch)
        ptc.set(
            "set_camera",
            scope.create_function(|lua, patch_val: LuaVal| {
                *ops_executed.borrow_mut() += 1;
                let patch: Value = lua.from_value(patch_val)?;
                host_cell
                    .borrow_mut()
                    .set_camera(patch)
                    .map_err(|e| capture_err(e, &last_host_diag))
            })?,
        )?;

        // ptc.set_render_settings(patch)
        ptc.set(
            "set_render_settings",
            scope.create_function(|lua, patch_val: LuaVal| {
                *ops_executed.borrow_mut() += 1;
                let patch: Value = lua.from_value(patch_val)?;
                host_cell
                    .borrow_mut()
                    .set_render_settings(patch)
                    .map_err(|e| capture_err(e, &last_host_diag))
            })?,
        )?;

        // ptc.log(msg)
        ptc.set(
            "log",
            scope.create_function(|_, msg: String| {
                let mut l = logs.borrow_mut();
                if l.len() < 256 {
                    l.push(msg);
                }
                Ok(())
            })?,
        )?;

        lua.globals().set("ptc", ptc)?;

        let val: LuaVal = lua.load(script).set_name("splax_ptc.luau").eval()?;
        let json_val: Value = match val {
            LuaVal::Nil => Value::Null,
            other => lua.from_value(other)?,
        };
        Ok(json_val)
    });

    match ret_json {
        Ok(return_value) => Ok(PtcRunOutput {
            return_value,
            logs: logs.into_inner(),
            ops_executed: ops_executed.into_inner(),
            spawned_ids: spawned_ids.into_inner(),
            patched_ids: patched_ids.into_inner(),
            deleted_ids: deleted_ids.into_inner(),
            instructions_used: counter.load(Ordering::Relaxed),
        }),
        Err(lua_err) => {
            if let Some(mut diag) = last_host_diag.into_inner() {
                // Preserve exact structured diagnostic while appending Luau stack line info
                diag.message = format!("{} (in Luau PTC: {})", diag.message, lua_err);
                Err(diag.to_tagged_string())
            } else {
                let diag = AgentDiagnostic::new(
                    "PTC_LUAU_ERROR",
                    "splax_ptc.luau",
                    format!("Luau Authoring PTC failed: {lua_err}"),
                    Vec::new(),
                    "Call splax_describe(kind='ptc', name='splax_ptc_luau') to inspect available `ptc.*` functions; transaction was rolled back cleanly.",
                );
                Err(diag.to_tagged_string())
            }
        }
    }
}

#[cfg(not(feature = "mlua-native"))]
pub fn run_authoring_ptc(
    _script: &str,
    _host: &mut dyn AuthoringPtcHost,
    _limits: PtcLimits,
) -> Result<PtcRunOutput, String> {
    let diag = engine_ecs::validation::AgentDiagnostic::new(
        "PTC_UNAVAILABLE",
        "splax_ptc_luau",
        "Sandboxed Luau Authoring PTC requires native `mlua-native` scripting support.",
        Vec::new(),
        "Use `splax_exec_batch` on Web/zero-scripting builds or run against native SplaX Studio/CLI.",
    );
    Err(diag.to_tagged_string())
}

#[cfg(all(test, feature = "mlua-native"))]
mod tests {
    use super::*;
    use engine_ecs::validation::{AgentDiagnostic, ValidationMode};
    use engine_ecs::world::{EntityBlueprint, EntityPatch, GameWorld, SceneMeta};
    use serde_json::json;

    struct MockPtcHost {
        world: GameWorld,
    }

    impl AuthoringPtcHost for MockPtcHost {
        fn state_graph(&mut self) -> Result<Value, String> {
            Ok(json!({ "entity_count": self.world.entity_count() }))
        }
        fn entities(&mut self, _tag: Option<String>) -> Result<Value, String> {
            Ok(json!(self.world.entity_ids().iter().map(|e| e.0).collect::<Vec<_>>()))
        }
        fn get_entity(&mut self, id_or_name: Value) -> Result<Value, String> {
            let id = id_or_name.as_u64().ok_or("expected id")?;
            Ok(serde_json::to_value(self.world.export_blueprint(engine_ecs::components::EntityId(id))).unwrap())
        }
        fn describe(&mut self, _kind: String, name: String) -> Result<Value, String> {
            Ok(json!({ "name": name }))
        }
        fn verify(&mut self, _checks: Option<String>) -> Result<Value, String> {
            Ok(json!({ "passed": true, "score": 100.0 }))
        }
        fn spawn(&mut self, blueprint: Value) -> Result<u64, String> {
            let bp: EntityBlueprint = serde_json::from_value(blueprint).map_err(|e| e.to_string())?;
            let id = self
                .world
                .try_spawn_blueprint(bp, ValidationMode::Strict)
                .map_err(|d| d.to_tagged_string())?;
            Ok(id.0)
        }
        fn patch(&mut self, id: u64, patch: Value, merge_components: bool) -> Result<Value, String> {
            let mut p: EntityPatch = serde_json::from_value(patch).map_err(|e| e.to_string())?;
            p.merge_components = merge_components;
            self.world
                .try_patch_entity_with_mode(
                    engine_ecs::components::EntityId(id),
                    p,
                    ValidationMode::Strict,
                )
                .map_err(|d| d.to_tagged_string())?;
            Ok(json!({ "ok": true }))
        }
        fn delete(&mut self, id: u64) -> Result<bool, String> {
            Ok(self.world.despawn(engine_ecs::components::EntityId(id)).is_some())
        }
        fn layout_solve(&mut self, _constraints: Value, _iterations: Option<usize>) -> Result<Value, String> {
            Ok(json!({ "converged": true }))
        }
        fn set_camera(&mut self, _patch: Value) -> Result<bool, String> {
            Ok(true)
        }
        fn set_render_settings(&mut self, _patch: Value) -> Result<bool, String> {
            Ok(true)
        }
    }

    #[test]
    fn ptc_spawns_loop_and_merges_and_blocks_unsafe_globals() {
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = MockPtcHost {
            world: GameWorld::new(SceneMeta::default()),
        };
        let script = r#"
            assert(io == nil and os == nil and dofile == nil, "sandbox must block unsafe globals")
            local ids = {}
            for i = 1, 3 do
                local id = ptc.spawn({
                    name = "Lamp_" .. i,
                    transform = { pos = { i * 2.0, 1.5, 0.0 }, rot_deg = {0,0,0}, scale = {1,1,1} },
                    components = { point_light = { intensity = 2.0, radius = 6.0 } }
                })
                ptc.patch(id, { components = { point_light = { intensity = 5.0 } } })
                table.insert(ids, id)
            end
            ptc.log("created " .. #ids .. " lamps")
            return { count = #ids, ids = ids }
        "#;
        let out = run_authoring_ptc(script, &mut host, PtcLimits::default()).expect("ptc ok");
        assert_eq!(out.spawned_ids.len(), 3);
        assert_eq!(out.patched_ids.len(), 3);
        assert_eq!(out.return_value["count"], 3);
        assert_eq!(out.logs, vec!["created 3 lamps"]);
    }

    #[test]
    fn ptc_propagates_strict_diagnostic_and_enforces_quotas() {
        engine_scene::plugins::ensure_builtin_components_registered();
        let mut host = MockPtcHost {
            world: GameWorld::new(SceneMeta::default()),
        };
        let bad_script = r#"
            ptc.spawn({
                name = "BadLamp",
                components = { point_ligh = { intensity = 1.0 } }
            })
        "#;
        let err = run_authoring_ptc(bad_script, &mut host, PtcLimits::default())
            .expect_err("typo component must fail");
        let diag = AgentDiagnostic::parse_tagged_str(&err).expect("structured diagnostic");
        assert_eq!(diag.code, "UNKNOWN_COMPONENT");
        assert!(diag.did_you_mean.contains(&"point_light".to_string()));

        // Infinite loop must hit instruction budget cleanly
        let loop_err = run_authoring_ptc(
            "while true do end",
            &mut host,
            PtcLimits {
                instruction_budget: 2_000,
                ..Default::default()
            },
        )
        .expect_err("infinite loop must terminate");
        assert!(loop_err.contains("budget exceeded"));
    }
}
