-- Phase 6 Smolder Volumetric Gameplay Ability: Tactical Smoke Grenade (007 Stealth LOS Blocking)
-- Demonstrates:
--   1. `ctx.volume.spawn_smoke(...)` spawning a live dense Smolder sparse smoke cloud with TTL
--   2. `ctx.volume.add_fluid_impulse(...)` disturbing nearby GPU 3D FluidSim smoke plumes
--   3. `ctx.volume.raycast_transmittance(guard_pos, hero_pos)` Beer-Lambert LOS occlusion check
--   4. Granting GAS `Status.Concealed` gameplay tag whenever volumetric transmittance < 0.25!

local M = {}

function M.on_activate(ctx)
    if not ctx.commit_ability() then
        return
    end

    local owner_pos = ctx.world.get_pos(ctx.owner)
    local guard_id = ctx.world.find_by_name("PatrolGuard")
    local drop_pos = { owner_pos[1], owner_pos[2] + 0.65, owner_pos[3] }

    if guard_id ~= nil then
        local gp = ctx.world.get_pos(guard_id)
        -- Deploy smoke grenade directly on the line of sight between Hero and PatrolGuard
        drop_pos = {
            (owner_pos[1] + gp[1]) * 0.5,
            (owner_pos[2] + gp[2]) * 0.5 + 0.55,
            (owner_pos[3] + gp[3]) * 0.5,
        }
    end

    -- 1. Spawn dense billowing tactical smoke cloud (TTL = 8s)
    ctx.volume.spawn_smoke("TacticalSmokeCloud", drop_pos, { 2.8, 2.4, 2.8 }, 3.8, 8.0)

    -- 2. Push radial turbulent burst into any nearby GPU 3D FluidSim volume
    ctx.volume.add_fluid_impulse(drop_pos, { 0.0, 1.0, 0.2 }, 3.5, 4.5)

    -- 3. Evaluate 007-style Beer-Lambert stealth line-of-sight transmittance!
    if guard_id ~= nil then
        local gp = ctx.world.get_pos(guard_id)
        local t, tau = ctx.volume.raycast_transmittance(
            { gp[1], gp[2] + 0.6, gp[3] },
            { owner_pos[1], owner_pos[2] + 0.6, owner_pos[3] }
        )
        if t < 0.25 then
            ctx.gas.add_tag(ctx.owner, "Status.Concealed")
            ctx.log(string.format("SmokeGrenade concealed Hero! T=%.3f (tau=%.2f)", t, tau))
        end
    end
end

return M
