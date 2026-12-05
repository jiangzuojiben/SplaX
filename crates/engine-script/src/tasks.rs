use engine_ecs::components::EntityId;
use engine_gas::GameplayTag;
use mlua::{RegistryKey, Value};

/// Suspension condition yielded by a Luau `AbilityTask` coroutine.
#[derive(Clone, Debug)]
pub enum TaskWaitCondition {
    Delay { remaining: f32 },
    NextTick,
    Event { tag: GameplayTag },
    TagAdded { target: EntityId, tag: GameplayTag },
    TagRemoved { target: EntityId, tag: GameplayTag },
}

/// Live suspended Luau coroutine implementing an active Unreal-style `GameplayAbility` with `AbilityTask`s.
pub struct RunningAbilityTask {
    pub handle: u64,
    pub owner: EntityId,
    pub ability_id: String,
    pub module_path: String,
    pub target: Option<EntityId>,
    pub thread_key: RegistryKey,
    pub wait: TaskWaitCondition,
}

/// Pure-Luau bootstrap helper injected into the sandboxed VM so `ctx.task.wait_*()` calls
/// `coroutine.yield(...)` natively inside Luau (avoiding Lua C-call yield boundaries!).
pub const TASK_API_BOOTSTRAP_LUAU: &str = r#"
local function __splax_make_task_api()
    return {
        wait_delay = function(seconds)
            return coroutine.yield({ __splax_wait = "delay", seconds = seconds or 0 })
        end,
        wait_next_tick = function()
            return coroutine.yield({ __splax_wait = "next_tick" })
        end,
        wait_event = function(tag)
            return coroutine.yield({ __splax_wait = "event", tag = tostring(tag or "") })
        end,
        wait_anim_notify = function(tag)
            return coroutine.yield({ __splax_wait = "event", tag = tostring(tag or "") })
        end,
        wait_tag_added = function(target_id, tag)
            return coroutine.yield({
                __splax_wait = "tag_added",
                target = tonumber(target_id) or 0,
                tag = tostring(tag or ""),
            })
        end,
        wait_tag_removed = function(target_id, tag)
            return coroutine.yield({
                __splax_wait = "tag_removed",
                target = tonumber(target_id) or 0,
                tag = tostring(tag or ""),
            })
        end,
    }
end
return __splax_make_task_api
"#;

/// Parse the table yielded by `__splax_make_task_api()` back into a Rust `TaskWaitCondition`.
pub fn parse_wait_condition(val: &Value, default_owner: EntityId) -> Option<TaskWaitCondition> {
    let Value::Table(tbl) = val else {
        return None;
    };
    let kind: String = tbl.get("__splax_wait").ok()?;
    match kind.as_str() {
        "delay" => {
            let sec: f32 = tbl.get("seconds").unwrap_or(0.0);
            Some(TaskWaitCondition::Delay {
                remaining: if sec.is_finite() { sec.max(0.0) } else { 0.0 },
            })
        }
        "next_tick" => Some(TaskWaitCondition::NextTick),
        "event" => {
            let tag: String = tbl.get("tag").unwrap_or_default();
            Some(TaskWaitCondition::Event {
                tag: GameplayTag::new(tag),
            })
        }
        "tag_added" => {
            let tid: u64 = tbl.get("target").unwrap_or(default_owner.0);
            let tag: String = tbl.get("tag").unwrap_or_default();
            Some(TaskWaitCondition::TagAdded {
                target: if tid == 0 { default_owner } else { EntityId(tid) },
                tag: GameplayTag::new(tag),
            })
        }
        "tag_removed" => {
            let tid: u64 = tbl.get("target").unwrap_or(default_owner.0);
            let tag: String = tbl.get("tag").unwrap_or_default();
            Some(TaskWaitCondition::TagRemoved {
                target: if tid == 0 { default_owner } else { EntityId(tid) },
                tag: GameplayTag::new(tag),
            })
        }
        _ => None,
    }
}
