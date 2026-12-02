--!strict
-- Frost Nova (`GA.FrostNova`): flagship Living World cryomancy ability!
-- Targets the selected entity, `RiverTargetSlime`, or the river bridge crossing,
-- injects deep frost chemistry (`radius = 3.6, strength = 1.0`) to flash-freeze river water & terrain,
-- applies `GE.FrostChill` damage + MoveSpeed slow to nearby targets, and executes `Cue.Vfx.FrostNova`!
local Ability = {}

function Ability.on_activate(ctx)
    local ok, reason = ctx.commit_ability()
    if not ok then
        ctx.warn("Frost Nova commit failed: " .. tostring(reason))
        return
    end

    local origin = ctx.world.get_pos(ctx.owner) or { 0.0, 0.5, 0.0 }
    local target_id: number? = ctx.target or ctx.world.find_by_name("RiverTargetSlime")
    local target_pos: { number }? = nil

    if target_id ~= nil then
        target_pos = ctx.world.get_pos(target_id)
    end
    if target_pos == nil then
        local bridges = ctx.world.find_by_tag("bridge")
        if #bridges > 0 then
            target_id = bridges[1]
            target_pos = ctx.world.get_pos(bridges[1])
        end
    end

    local tx: number
    local ty: number
    local tz: number
    if target_pos ~= nil then
        tx = target_pos[1]
        ty = target_pos[2]
        tz = target_pos[3]
    else
        tx = origin[1]
        ty = origin[2]
        tz = origin[3]
    end

    -- Inject deep frost across the river & riverbank (wet river cells convert moisture into solid ice!)
    ctx.chem.inject(tx, tz, "frost", 3.6, 1.0)
    if ctx.terrain.is_underwater(tx, tz) then
        ctx.terrain.add_trail(tx, tz, "ripple", 1.8, 1.25)
    end

    local nova_pos = { tx, ty + 0.35, tz }
    ctx.physics.apply_impulse(nova_pos, { 0.0, 2.2, 0.0 }, 2.6)

    -- Collect unique GAS targets (explicit target + AoE radius)
    local applied: { [number]: boolean } = {}
    local victims = ctx.world.query_radius(nova_pos, 3.6, ctx.owner)
    if target_id ~= nil and target_id ~= ctx.owner then
        table.insert(victims, 1, target_id)
    end

    local hit_count = 0
    for _, vid in ipairs(victims) do
        if not applied[vid] and ctx.gas.get_attr(vid, "Health") ~= nil then
            applied[vid] = true
            hit_count += 1
            -- Instant frost chill damage
            ctx.gas.apply_effect(vid, {
                id = "GE.FrostChillDamage",
                policy = "Instant",
                modifiers = {
                    {
                        attr = "Health",
                        op = "Add",
                        value = -16.0,
                    },
                },
                asset_tags = { "Effect.Element.Frost" },
                cues = { "Cue.Hit.Flash" },
            })
            -- Lingering MoveSpeed slow + chilled status tag
            ctx.gas.apply_effect(vid, {
                id = "GE.FrostChill",
                duration = 3.5,
                stacking = "AggregateByTarget",
                max_stacks = 1,
                refresh_duration_on_stack = true,
                modifiers = {
                    {
                        attr = "MoveSpeed",
                        op = "Multiply",
                        value = 0.55,
                    },
                },
                granted_tags = { "State.Debuff.Chilled" },
                asset_tags = { "Effect.Element.Frost" },
            })
        end
    end

    ctx.cue("Cue.Vfx.FrostNova", {
        pos = nova_pos,
        radius = 3.6,
        target = target_id,
    })
    ctx.world.spawn_particle_burst("FrostNovaVfx", nova_pos, { 148, 236, 255 }, 72, 1.25, 0.42)

    ctx.log(string.format(
        "Frost Nova surged at (%.2f, %.2f, %.2f): froze river/terrain & chilled %d GAS target(s)",
        tx, ty, tz, hit_count
    ))
end

function Ability.on_end(ctx, cancelled)
    if cancelled then
        ctx.warn("Frost Nova interrupted!")
    end
end

return Ability
