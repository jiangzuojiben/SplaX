--!strict
-- Crater Slam (`GA.CraterSlam`): flagship Terrain + Animation + GAS + MPM ability!
-- Plays KnightPuppet's `Attack_Slam` clip, waits for `Notify.Slam.Impact`, carves a live
-- Play-mode impact crater via `ctx.terrain.stamp_crater`, triggers interactive TerrainTrails
-- (water Ripple if submerged, else Print + Press grass shockwave), blasts nearby MPM bodies,
-- and deals GAS damage!
local Ability = {}

function Ability.on_activate(ctx)
    local origin = ctx.world.get_pos(ctx.owner) or { 0, 1.0, 0 }
    ctx.log("KnightPuppet winding up Crater Slam...")
    ctx.anim.set_trigger("Attack")
    ctx.cue("Cue.Charge.Gravity", { pos = origin })

    -- Synchronize impact precisely with KnightPuppet's `Notify.Slam.Impact` animation keyframe!
    ctx.task.wait_anim_notify("Notify.Slam.Impact")

    local ok, reason = ctx.commit_ability()
    if not ok then
        ctx.warn("Crater Slam commit failed: " .. tostring(reason))
        return
    end

    origin = ctx.world.get_pos(ctx.owner) or origin
    local impact_x = origin[1] + 0.95
    local impact_z = origin[3] - 0.15
    local ground_y = ctx.terrain.get_height(impact_x, impact_z) or origin[2]

    -- Carve live Play-mode crater (mutates play_world & MPM terrain_height_tex; rolls back 100% on Stop!)
    ctx.terrain.stamp_crater(impact_x, impact_z, 1.55, 0.72)

    -- Stamp interactive GPU TerrainTrails matching surface material (water ripple vs ground print+press)
    if ctx.terrain.is_underwater(impact_x, impact_z) then
        ctx.terrain.add_trail(impact_x, impact_z, "ripple", 1.35, 1.45)
    else
        ctx.terrain.add_trail(impact_x, impact_z, "print", 1.25, 1.30)
        ctx.terrain.add_trail(impact_x, impact_z, "press", 1.85, 1.25)
    end

    local impact_pos = { impact_x, ground_y + 0.25, impact_z }
    ctx.physics.apply_impulse(impact_pos, { 0.0, 7.6, 0.0 }, 3.5)
    ctx.anim.squash_stretch(0.76, 0.20)
    ctx.cue("Cue.Impact.Shockwave", { pos = impact_pos, radius = 3.5 })

    local targets = ctx.world.query_radius(impact_pos, 3.5, ctx.owner)
    local hits = 0
    for _, tid in ipairs(targets) do
        local hp = ctx.gas.get_attr(tid, "Health")
        if hp ~= nil then
            hits += 1
            ctx.gas.apply_effect(tid, {
                id = "GE.CraterSlamDamage",
                policy = "Instant",
                modifiers = {
                    {
                        attr = "Health",
                        op = "Add",
                        source_attr = "AttackPower",
                        coeff = -1.8,
                        bias = -18.0,
                    },
                },
                cues = { "Cue.Hit.Flash" },
            })
        end
    end

    local new_h = ctx.terrain.get_height(impact_x, impact_z) or ground_y
    ctx.log(string.format(
        "Crater Slam impacted (%.2f, %.2f): height %.2f -> %.2f, hit %d GAS target(s)",
        impact_x, impact_z, ground_y, new_h, hits
    ))
end

function Ability.on_end(ctx, cancelled)
    if cancelled then
        ctx.warn("Crater Slam interrupted!")
    end
end

return Ability
