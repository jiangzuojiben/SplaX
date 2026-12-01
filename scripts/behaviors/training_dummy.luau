--!strict
-- Training Dummy actor script: reacts to combat hits and auto-regenerates when Health drops low.
local Dummy = {}

function Dummy.on_init(ctx)
    local max_hp = ctx.gas.get_attr(ctx.owner, "MaxHealth") or 150
    ctx.log(string.format("TrainingDummy #%d ready (MaxHP=%.0f)", ctx.owner, max_hp))
end

function Dummy.on_event(ctx, tag, magnitude, payload)
    if tag == "Event.Combat.Hit" then
        local hp = ctx.gas.get_attr(ctx.owner, "Health") or 0
        local source_ability = if type(payload) == "table" and payload.ability ~= nil then tostring(payload.ability) else "attack"
        ctx.log(string.format("TrainingDummy hit by %s! Remaining HP: %.1f", source_ability, hp))
    end
end

function Dummy.on_tick(ctx, dt)
    local threshold = ctx.params.regen_threshold or 45.0
    local hp = ctx.gas.get_attr(ctx.owner, "Health")
    if hp ~= nil and hp < threshold and not ctx.gas.has_tag(ctx.owner, "Cooldown.DummyRegen") then
        ctx.gas.apply_effect(ctx.owner, {
            id = "GE.DummyRegen",
            policy = "Instant",
            modifiers = { { attr = "Health", op = "Add", value = 50.0 } },
        })
        ctx.gas.apply_effect(ctx.owner, {
            id = "GE.DummyRegenCD",
            duration = 4.0,
            granted_tags = { "Cooldown.DummyRegen" },
        })
        ctx.log("TrainingDummy triggered emergency self-repair (+50 HP)")
    end
end

return Dummy
