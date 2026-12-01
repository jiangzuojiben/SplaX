--!strict
-- Arcane Shield: grants temporary Armor & MoveSpeed buff + State.Buff.Shielded tag for 5s.
local Ability = {}

function Ability.on_activate(ctx)
    local ok, reason = ctx.commit_ability()
    if not ok then
        ctx.warn("ArcaneShield commit failed: " .. tostring(reason))
        return
    end

    ctx.gas.apply_effect(ctx.owner, {
        id = "GE.ArcaneShield",
        duration = 5.0,
        stacking = "AggregateByTarget",
        max_stacks = 2,
        refresh_duration_on_stack = true,
        modifiers = {
            { attr = "Armor", op = "Add", value = 35.0 },
            { attr = "MoveSpeed", op = "Multiply", value = 1.25 },
        },
        granted_tags = { "State.Buff.Shielded" },
        cues = { "Cue.Buff.Shield" },
    })
    ctx.log("Arcane Shield active (+35 Armor, 1.25x MoveSpeed for 5s)")
end

return Ability
