--!strict
-- Centralized GameplayCue presentation handler decoupled from gameplay rules.
-- Drives real Pixel-GS particle bursts (auto-expiring TTL & persistent auras) and hit/ember flashes
-- across BOTH instanced and unified MPM scenes via zero-reset GPU overlay & tint override!
local Cues = {}

local shield_saved_colors: { [number]: { rgb: { number }, ramp: number } } = {}

local function cue_pos(ctx, cue, fallback_entity: number?): { number }
    if type(cue.position) == "table" and cue.position[1] ~= nil then
        return cue.position
    end
    if type(cue.payload) == "table" and type(cue.payload.pos) == "table" and cue.payload.pos[1] ~= nil then
        return cue.payload.pos
    end
    if fallback_entity ~= nil and fallback_entity > 0 then
        local p = ctx.world.get_pos(fallback_entity)
        if p ~= nil then
            return p
        end
    end
    return { 0, 0.8, 0 }
end

function Cues.on_cue(ctx, cue)
    local tag = cue.cue_tag or ""
    local op = cue.op or "executed"
    local src = cue.source_entity or 0
    local dst = cue.target_entity or 0

    if tag == "Cue.Charge.Gravity" and op == "executed" then
        local pos = cue_pos(ctx, cue, src)
        ctx.world.spawn_particle_burst(
            "CueCharge_" .. tostring(src),
            { pos[1], pos[2] + 0.25, pos[3] },
            { 130, 175, 255 },
            56,
            0.75,
            0.28
        )
        if src > 0 then
            ctx.world.flash_color(src, { 185, 225, 255 }, 0.20, 0)
        end
        ctx.log("[Cue] Gravity charge pulse around #" .. tostring(src))
    elseif tag == "Cue.Impact.Shockwave" and op == "executed" then
        local pos = cue_pos(ctx, cue, src)
        ctx.world.spawn_particle_burst(
            "CueShockwave_" .. tostring(src),
            { pos[1], pos[2] + 0.18, pos[3] },
            { 255, 224, 115 },
            112,
            1.35,
            0.45
        )
        ctx.log("[Cue] Shockwave impact at target #" .. tostring(dst))
    elseif tag == "Cue.Burn.Tick" and op == "executed" then
        local pos = cue_pos(ctx, cue, dst)
        ctx.world.spawn_particle_burst(
            "CueBurn_" .. tostring(dst),
            { pos[1], pos[2] + 0.35, pos[3] },
            { 255, 95, 35 },
            36,
            0.48,
            0.35
        )
        if dst > 0 then
            ctx.world.flash_color(dst, { 255, 115, 45 }, 0.12, 0)
        end
        ctx.log(string.format("[Cue] Burn tick (%.1f) on #%d", cue.magnitude or 0, dst))
    elseif tag == "Cue.Buff.Shield" and op == "on_active" then
        if dst > 0 then
            if shield_saved_colors[dst] == nil then
                local orig_rgb, orig_ramp = ctx.world.get_color(dst)
                if orig_rgb ~= nil then
                    shield_saved_colors[dst] = {
                        rgb = orig_rgb,
                        ramp = orig_ramp or 0,
                    }
                end
            end
            ctx.world.set_color(dst, { 115, 240, 255 }, 0)
            local aura_name = "CueShieldAura_" .. tostring(dst)
            if ctx.world.find_by_name(aura_name) == nil then
                local pos = cue_pos(ctx, cue, dst)
                ctx.world.spawn_particle_burst(
                    aura_name,
                    { pos[1], pos[2] + 0.20, pos[3] },
                    { 105, 235, 255 },
                    48,
                    0.68
                )
            end
        end
        ctx.log("[Cue] Arcane Shield aura activated on #" .. tostring(dst))
    elseif tag == "Cue.Buff.Shield" and op == "while_active" then
        local pos = cue_pos(ctx, cue, dst)
        ctx.world.spawn_particle_burst(
            "CueShieldRefresh_" .. tostring(dst),
            { pos[1], pos[2] + 0.25, pos[3] },
            { 165, 250, 255 },
            32,
            0.78,
            0.28
        )
        ctx.log("[Cue] Arcane Shield aura refreshed on #" .. tostring(dst))
    elseif tag == "Cue.Buff.Shield" and op == "removed" then
        if dst > 0 then
            local saved = shield_saved_colors[dst]
            if saved ~= nil then
                ctx.world.set_color(dst, saved.rgb, saved.ramp)
                shield_saved_colors[dst] = nil
            end
            local aura_id = ctx.world.find_by_name("CueShieldAura_" .. tostring(dst))
            if aura_id ~= nil then
                ctx.world.despawn(aura_id)
            end
        end
        ctx.log("[Cue] Arcane Shield faded on #" .. tostring(dst))
    elseif tag == "Cue.Hit.Flash" and op == "executed" then
        local pos = cue_pos(ctx, cue, dst)
        if dst > 0 then
            ctx.world.flash_color(dst, { 255, 255, 255 }, 0.14, 0)
        end
        ctx.world.spawn_particle_burst(
            "CueHitSpark_" .. tostring(dst),
            { pos[1], pos[2] + 0.30, pos[3] },
            { 255, 248, 200 },
            44,
            0.55,
            0.25
        )
        ctx.log(string.format("[Cue] Hit impact (%.1f) on #%d", cue.magnitude or 0, dst))
    end
end

return Cues
