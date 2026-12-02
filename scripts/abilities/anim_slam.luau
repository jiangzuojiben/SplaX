--!strict
-- Anim Slam: plays the Knight's Attack_Slam skeletal clip with Stepped Pixel FPS,
-- suspends via ctx.task.wait_anim_notify("Notify.Slam.Impact"), triggers squash-and-stretch,
-- detonates an MPM radial impulse + Pixel-GS VFX burst, and applies GAS damage to targets!
local Ability = {}

function Ability.on_activate(ctx)
    local ok, reason = ctx.commit_ability()
    if not ok then
        ctx.warn("Anim Slam commit failed: " .. tostring(reason))
        return
    end

    ctx.log("Swinging Warhammer (Attack_Slam)...")
    ctx.anim.play("Attack_Slam", 0.06)

    -- Wait for the exact authored AnimNotify keyframe on Attack_Slam (t = 0.24s)
    local notify = ctx.task.wait_anim_notify("Notify.Slam.Impact")
    local origin = ctx.world.get_pos(ctx.owner) or { -0.85, 0.4, 0.0 }
    local impact_pos = { origin[1] + 1.15, 0.45, origin[3] + 0.1 }

    -- Secondary-motion squash-and-stretch punch on impact!
    ctx.anim.squash_stretch(0.76, 0.18)

    -- Unified WGSL MLS-MPM shockwave + Pixel-GS hit burst VFX
    ctx.physics.apply_impulse(impact_pos, { 3.2, 6.8, 0.0 }, 2.6)
    ctx.cue("Cue.Impact.Shockwave", {
        pos = impact_pos,
        radius = 2.6,
        magnitude = notify and notify.magnitude or 45.0,
    })

    local targets = ctx.world.query_radius(impact_pos, 2.4, ctx.owner)
    local hit_count = 0
    for _, tid in ipairs(targets) do
        local hp = ctx.gas.get_attr(tid, "Health")
        if hp ~= nil then
            hit_count += 1
            ctx.gas.apply_effect(tid, {
                id = "GE.WarhammerDamage",
                policy = "Instant",
                modifiers = {
                    {
                        attr = "Health",
                        op = "Add",
                        source_attr = "AttackPower",
                        coeff = -1.4,
                        bias = -12.0,
                    },
                },
                cues = { "Cue.Hit.Flash" },
            })
            ctx.gas.send_event(tid, "Event.Combat.Hit", 45.0, {
                ability = "GA.AnimSlam",
                attacker = ctx.owner,
            })
        end
    end

    ctx.log(string.format("Warhammer Slam impacted! Hit %d GAS target(s)", hit_count))
end

function Ability.on_end(ctx, cancelled)
    if cancelled then
        ctx.warn("Anim Slam was interrupted!")
    end
end

return Ability
