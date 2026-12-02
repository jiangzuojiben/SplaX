--!strict
-- Fireball Blast (`GA.FireballBlast`): flagship Living World pyromancy ability!
-- Targets the selected entity or nearest WoodenBridge / OilBarrel / Watchtower,
-- injects oil + fire chemistry (igniting wildfire & burning wooden structures),
-- blasts destructible voxels & detonates nearby explosive barrels into MPM rigid debris,
-- launches nearby MPM bodies with an upward shockwave impulse, and fires `Cue.Vfx.FireballBurst`!
local Ability = {}

local function pick_nearest_by_tags(ctx, origin: { number }, tags: { string }): (number?, { number }?)
    local ox, oz = origin[1] or 0.0, origin[3] or 0.0
    for _, tag in ipairs(tags) do
        local ids = ctx.world.find_by_tag(tag)
        local best_id: number? = nil
        local best_pos: { number }? = nil
        local best_d2 = math.huge
        for _, eid in ipairs(ids) do
            if eid ~= ctx.owner then
                local p = ctx.world.get_pos(eid)
                if p ~= nil then
                    local dx = p[1] - ox
                    local dz = p[3] - oz
                    local d2 = dx * dx + dz * dz
                    if d2 < best_d2 then
                        best_d2 = d2
                        best_id = eid
                        best_pos = p
                    end
                end
            end
        end
        if best_pos ~= nil then
            return best_id, best_pos
        end
    end
    return nil, nil
end

function Ability.on_activate(ctx)
    local ok, reason = ctx.commit_ability()
    if not ok then
        ctx.warn("Fireball Blast commit failed: " .. tostring(reason))
        return
    end

    local origin = ctx.world.get_pos(ctx.owner) or { 0.0, 0.5, 0.0 }
    local target_id: number? = ctx.target
    local target_pos: { number }? = nil

    if target_id ~= nil then
        target_pos = ctx.world.get_pos(target_id)
    end
    if target_pos == nil then
        target_id, target_pos = pick_nearest_by_tags(ctx, origin, { "bridge", "explosive", "watchtower", "destructible" })
    end

    local tx: number
    local ty: number
    local tz: number
    if target_pos ~= nil then
        tx = target_pos[1]
        ty = target_pos[2]
        tz = target_pos[3]
    else
        tx = origin[1] + 2.0
        tz = origin[3]
        ty = ctx.terrain.get_height(tx, tz) or origin[2]
    end

    -- Inject flammable oil slick first so fire ignites immediately on the same tick!
    ctx.chem.inject(tx, tz, "oil", 1.4, 0.45)
    ctx.chem.inject(tx, tz, "fire", 2.4, 1.0)

    -- Blast destructible voxels (bridge deck, watchtower pillars, oil barrels) into DynamicRigid MPM debris
    local blast_pos = { tx, ty + 0.5, tz }
    ctx.destruct.blast(blast_pos, 1.85, 7.5)

    -- Launch MPM bodies & detached voxel debris upward with a fiery blast impulse
    ctx.physics.apply_impulse(blast_pos, { 0.0, 6.8, 0.0 }, 3.2)

    -- Apply instant fire impact damage to GAS targets caught inside the blast zone
    local victims = ctx.world.query_radius(blast_pos, 2.5, ctx.owner)
    local hit_count = 0
    for _, vid in ipairs(victims) do
        if ctx.gas.get_attr(vid, "Health") ~= nil then
            hit_count += 1
            ctx.gas.apply_effect(vid, {
                id = "GE.FireballBlast",
                policy = "Instant",
                modifiers = {
                    {
                        attr = "Health",
                        op = "Add",
                        value = -24.0,
                    },
                },
                asset_tags = { "Effect.Element.Fire" },
                cues = { "Cue.Hit.Flash" },
            })
        end
    end

    -- Execute Fireball VFX GameplayCue & burst particles
    ctx.cue("Cue.Vfx.FireballBurst", {
        pos = blast_pos,
        radius = 2.4,
        target = target_id,
    })
    ctx.world.spawn_particle_burst("FireballBurstVfx", blast_pos, { 255, 118, 36 }, 80, 1.15, 0.40)

    ctx.log(string.format(
        "Fireball Blast detonated at (%.2f, %.2f, %.2f): ignited fire+oil, blasted destructibles, hit %d GAS target(s)",
        tx, ty, tz, hit_count
    ))
end

function Ability.on_end(ctx, cancelled)
    if cancelled then
        ctx.warn("Fireball Blast interrupted!")
    end
end

return Ability
