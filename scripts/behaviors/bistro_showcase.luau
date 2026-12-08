--!strict
-- Amazon Lumberyard Bistro Pixel Showcase controller:
-- - `N`: Toggle Parisian Golden Day <-> Cobalt Dusk Night lighting preset (`bistro_day.preset.ron` / `bistro_night.preset.ron`)
-- - `1`..`4`: Switch among 4 showcase cameras (`Street_Hero`, `Alley_Bounce`, `Patio_Close`, `Interior_Bar`)
-- - `P`: Toggle virtual pixel scale (`1x` crisp native <-> `2x` pixel grid)
local M = {}

local NIGHT_MODE = false
local PIXEL_SCALE = 1

local CAMERA_NAMES = {
    "Cam_Bistro_Street_Hero",
    "Cam_Bistro_Alley_Bounce",
    "Cam_Bistro_Patio_Close",
    "Cam_Bistro_Interior_Bar",
}

local function apply_time_of_day(ctx, is_night: boolean)
    ctx.world.set_group_active("sky_day", not is_night)
    ctx.world.set_group_active("sky_night", is_night)
    if is_night then
        ctx.render.apply_lighting_preset("res://assets/presets/bistro_night.preset.ron")
        local sun = ctx.world.find_by_name("SunLight")
        if sun ~= nil then
            ctx.world.set_light(sun, 0.45, { 0.20, 0.34, 0.68 }, true)
        end
        for _, lid in ipairs(ctx.world.find_by_tag("streetlamp")) do
            ctx.world.set_light(lid, 3.2, { 1.0, 0.72, 0.38 }, true)
        end
        for _, lid in ipairs(ctx.world.find_by_tag("patio")) do
            ctx.world.set_light(lid, 2.8, { 1.0, 0.66, 0.32 }, true)
        end
        for _, lid in ipairs(ctx.world.find_by_tag("interior")) do
            ctx.world.set_light(lid, 2.4, { 1.0, 0.76, 0.46 }, true)
        end
    else
        ctx.render.apply_lighting_preset("res://assets/presets/bistro_day.preset.ron")
        local sun = ctx.world.find_by_name("SunLight")
        if sun ~= nil then
            ctx.world.set_light(sun, 2.15, { 1.0, 0.92, 0.80 }, true)
        end
        for _, lid in ipairs(ctx.world.find_by_tag("streetlamp")) do
            ctx.world.set_light(lid, 0.75, { 1.0, 0.78, 0.46 }, true)
        end
        for _, lid in ipairs(ctx.world.find_by_tag("patio")) do
            ctx.world.set_light(lid, 0.90, { 1.0, 0.62, 0.30 }, true)
        end
        for _, lid in ipairs(ctx.world.find_by_tag("interior")) do
            ctx.world.set_light(lid, 1.65, { 1.0, 0.80, 0.56 }, true)
        end
    end
end

function M.on_ready(ctx, _self)
    NIGHT_MODE = false
    PIXEL_SCALE = 1
    ctx.debug.cvar_set("r.pixel_scale", PIXEL_SCALE)
end

function M.on_frame(ctx, _self, _dt)
    if ctx.input.just_pressed("N") then
        NIGHT_MODE = not NIGHT_MODE
        apply_time_of_day(ctx, NIGHT_MODE)
    end
    if ctx.input.just_pressed("P") then
        PIXEL_SCALE = if PIXEL_SCALE == 2 then 1 else 2
        ctx.debug.cvar_set("r.pixel_scale", PIXEL_SCALE)
    end
    for idx, cam_name in ipairs(CAMERA_NAMES) do
        if ctx.input.just_pressed(tostring(idx)) then
            local cam_id = ctx.world.find_by_name(cam_name)
            if cam_id ~= nil then
                ctx.camera.set_active(cam_id)
            end
        end
    end
end

return M
