--!strict
-- Chain Lightning (`GA.ChainLightning`): flagship Living World electromancy ability!
-- Targets the selected entity or `RiverTargetSlime` in the wet river,
-- injects electrical charge (`radius = 3.2, strength = 1.0`) across conductive river water,
-- reads `ctx.chem.get_moisture` & `ctx.chem.get_charge` to deal 2x shock damage to wet/electrified targets,
-- applies `GE.ShockArc`, and executes `Cue.Vfx.ChainLightning`!
local Ability = {}

local function is_conductive_target(ctx, tid: number, x: number, z: number): (boolean, number, number)
    local moisture = ctx.chem.get_moisture(x, z)
    local charge = ctx.chem.get_charge(x, z)
    local wet_or_charged = (moisture >= 0.25)
        or (charge >= 0.15)
        or ctx.terrain.is_underwater(x, z)
        or ctx.gas.has_tag(tid, "State.Wet")
        or ctx.gas.has_tag(tid, "State.Electrified")
    return wet_or_charged, moisture, charge
end

function Ability.on_activate(ctx)
    local ok, reason = ctx.commit_ability()
    if not ok then
        ctx.warn("Chain Lightning commit failed: " .. tostring(reason))
        return
    end

    local origin = ctx.world.get_pos(ctx.owner) or { 0.0, 0.5, 0.0 }
    local target_id: number? = ctx.target or ctx.world.find_by_name("RiverTargetSlime")
    local target_pos: { number }? = nil

    if target_id ~= nil then
        target_pos = ctx.world.get_pos(target_id)
    end
    if target_pos == nil then
        local tagged = ctx.world.find_by_tag("target")
        if #tagged > 0 then
            target_id = tagged[1]
            target_pos = ctx.world.get_pos(tagged[1])
        end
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
        tx = origin[1] + 2.0
        tz = origin[3]
        ty = ctx.terrain.get_height(tx, tz) or origin[2]
    end

    -- Sample moisture & charge BEFORE injecting so wet-river conduction is evaluated accurately
    local pre_moisture = ctx.chem.get_moisture(tx, tz)
    local pre_charge = ctx.chem.get_charge(tx, tz)

    local arc_pos = { tx, ty + 0.45, tz }
    ctx.physics.apply_impulse(arc_pos, { 0.0, 4.2, 0.0 }, 2.4)

    -- Collect unique GAS targets (primary target + chained nearby targets)
    local hit_set: { [number]: boolean } = {}
    local candidates = ctx.world.query_radius(arc_pos, 3.8, ctx.owner)
    if target_id ~= nil and target_id ~= ctx.owner then
        table.insert(candidates, 1, target_id)
    end

    local base_damage = 18.0
    local hit_count = 0
    local any_amplified = false

    for _, vid in ipairs(candidates) do
        if not hit_set[vid] and ctx.gas.get_attr(vid, "Health") ~= nil then
            hit_set[vid] = true
            hit_count += 1

            local vp = ctx.world.get_pos(vid) or arc_pos
            local amplified, m, c = is_conductive_target(ctx, vid, vp[1], vp[3])
            if not amplified and (pre_moisture >= 0.25 or pre_charge >= 0.15) then
                amplified = true
            end
            if amplified then
                any_amplified = true
            end

            local final_dmg = if amplified then base_damage * 2.0 else base_damage
            ctx.gas.apply_effect(vid, {
                id = "GE.ShockArc",
                policy = "Instant",
                modifiers = {
                    {
                        attr = "Health",
                        op = "Add",
                        value = -final_dmg,
                    },
                },
                asset_tags = { "Effect.Element.Electricity" },
                cues = { "Cue.Hit.Flash" },
            })
            ctx.gas.apply_effect(vid, {
                id = "GE.ShockArcStatus",
                duration = 2.0,
                granted_tags = { "State.Debuff.Shocked" },
                asset_tags = { "Effect.Element.Electricity" },
            })
            ctx.gas.send_event(vid, "Event.Combat.Shock", final_dmg, {
                ability = "GA.ChainLightning",
                amplified = amplified,
                moisture = m,
                charge = c,
            })
        end
    end

    -- Inject high-voltage electrical arc into the environment chemistry field AFTER evaluating
    -- pre-existing conductivity so dry targets do not self-amplify from this same cast!
    ctx.chem.inject(tx, tz, "electricity", 3.2, 1.0)

    ctx.cue("Cue.Vfx.ChainLightning", {
        pos = arc_pos,
        radius = 3.2,
        target = target_id,
        amplified = any_amplified,
    })
    ctx.world.spawn_particle_burst("ChainLightningVfx", arc_pos, { 165, 224, 255 }, 68, 1.15, 0.35)

    ctx.log(string.format(
        "Chain Lightning arced at (%.2f, %.2f, %.2f): moisture=%.2f, charge=%.2f, hit %d target(s), wet_2x=%s",
        tx, ty, tz, pre_moisture, pre_charge, hit_count, tostring(any_amplified)
    ))
end

function Ability.on_end(ctx, cancelled)
    if cancelled then
        ctx.warn("Chain Lightning interrupted!")
    end
end

return Ability
