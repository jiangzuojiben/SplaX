--!strict
-- Fire DoT: applies a stacking periodic burn (4.0s duration, 0.5s period, max 3 stacks) to target!
local Ability = {}

function Ability.on_activate(ctx)
    local target_id = ctx.target or ctx.world.find_by_name("TrainingDummy")
    if target_id == nil then
        local origin = ctx.world.get_pos(ctx.owner) or { 0, 0.8, 0 }
        local nearby = ctx.world.query_radius(origin, 6.0, ctx.owner)
        for _, tid in ipairs(nearby) do
            if ctx.gas.get_attr(tid, "Health") ~= nil then
                target_id = tid
                break
            end
        end
    end

    if target_id == nil then
        ctx.warn("FireDot found no valid GAS target")
        return
    end

    local ok, reason = ctx.commit_ability()
    if not ok then
        ctx.warn("FireDot commit failed: " .. tostring(reason))
        return
    end

    ctx.gas.apply_effect(target_id, {
        id = "GE.Burn",
        duration = 4.0,
        period = 0.5,
        execute_periodic_on_apply = true,
        stacking = "AggregateByTarget",
        max_stacks = 3,
        refresh_duration_on_stack = true,
        modifiers = {
            { attr = "Health", op = "Add", value = -6.0 },
        },
        granted_tags = { "State.Debuff.Burn" },
        asset_tags = { "Effect.Element.Fire" },
        cues = { "Cue.Burn.Tick" },
    })
    ctx.gas.send_event(target_id, "Event.Combat.Hit", 6.0, {
        ability = "Ability.FireDot",
        attacker = ctx.owner,
    })
    ctx.log("Ignited entity #" .. tostring(target_id) .. " with stacking GE.Burn!")
end

return Ability
