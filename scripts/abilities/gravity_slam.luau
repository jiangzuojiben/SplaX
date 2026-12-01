--!strict
-- Gravity Slam: channels for 0.22s (interruptible by Stun), commits Mana+Cooldown,
-- unleashes a real GPU MPM radial shockwave, and damages + stuns nearby GAS targets!
local Ability = {}

function Ability.on_activate(ctx)
    local origin = ctx.world.get_pos(ctx.owner) or { 0, 0.8, 0 }
    ctx.log("Charging Gravity Slam...")
    ctx.cue("Cue.Charge.Gravity", { pos = origin })

    -- Coroutine AbilityTask: suspend across frames while channeling
    ctx.task.wait_delay(0.22)

    local ok, reason = ctx.commit_ability()
    if not ok then
        ctx.warn("Gravity Slam commit failed: " .. tostring(reason))
        return
    end

    origin = ctx.world.get_pos(ctx.owner) or origin
    -- Trigger unified WGSL MLS-MPM radial shockwave on GPU!
    ctx.physics.apply_impulse(origin, { 0, 7.8, 0 }, 3.4)
    ctx.cue("Cue.Impact.Shockwave", { pos = origin, radius = 3.4 })

    local targets = ctx.world.query_radius(origin, 3.4, ctx.owner)
    local hit_count = 0
    for _, tid in ipairs(targets) do
        local hp = ctx.gas.get_attr(tid, "Health")
        if hp ~= nil then
            hit_count += 1
            ctx.gas.apply_effect(tid, {
                id = "GE.SlamDamage",
                policy = "Instant",
                modifiers = {
                    {
                        attr = "Health",
                        op = "Add",
                        source_attr = "AttackPower",
                        coeff = -1.5,
                        bias = -10.0,
                    },
                },
                cues = { "Cue.Hit.Flash" },
            })
            ctx.gas.apply_effect(tid, {
                id = "GE.SlamStun",
                duration = 1.5,
                granted_tags = { "State.Debuff.Stun" },
            })
            ctx.gas.send_event(tid, "Event.Combat.Hit", 40.0, {
                ability = "Ability.GravitySlam",
                attacker = ctx.owner,
            })
        end
    end
    ctx.log(string.format("Gravity Slam detonated! Hit %d GAS target(s) + MPM shockwave", hit_count))
end

function Ability.on_end(ctx, cancelled)
    if cancelled then
        ctx.warn("Gravity Slam was interrupted!")
    end
end

return Ability
