--!strict
-- Intel New Sponza Pixel-Stylized 3DGS Showcase controller:
-- - Subtle multi-frequency candlelight flicker on all `candle` PointLightComp entities
-- - `N`: Toggle Day <-> Night lighting preset (`sponza_day.preset.ron` / `sponza_night.preset.ron`)
-- - `1`..`4`: Switch among 4 architectural CameraComp views
-- - `P`: Toggle virtual pixel scale (1x crisp native resolution <-> 2x chunky pixel grid)
local M = {}

local NIGHT_MODE = false
local PIXEL_SCALE = 1

local CAMERA_NAMES = {
    "Cam_Atrium_Hero",
    "Cam_Colonnade_Sunlight",
    "Cam_Upper_Gallery_Ivy",
    "Cam_Candle_Courtyard",
}

local CANDLE_BASE_DAY = 0.55
local CANDLE_BASE_NIGHT = 3.2

local function apply_time_of_day(ctx, is_night: boolean)
    local candles_mesh = ctx.world.find_by_name("Sponza_Candles")
    if candles_mesh ~= nil then
        ctx.world.set_active(candles_mesh, is_night)
    end
    ctx.world.set_group_active("sky_day", not is_night)
    ctx.world.set_group_active("sky_night", is_night)
    if is_night then
        ctx.render.apply_lighting_preset("res://assets/presets/sponza_night.preset.ron")
        local sun = ctx.world.find_by_name("SunLight")
        if sun ~= nil then
            ctx.world.set_light(sun, 1.0, { 0.18, 0.32, 0.68 }, true)
        end
        for _, cid in ipairs(ctx.world.find_by_tag("candle")) do
            ctx.world.set_light(cid, CANDLE_BASE_NIGHT, { 1.0, 0.56, 0.18 }, true)
        end
    else
        ctx.render.apply_lighting_preset("res://assets/presets/sponza_day.preset.ron")
        local sun = ctx.world.find_by_name("SunLight")
        if sun ~= nil then
            ctx.world.set_light(sun, 1.30, { 1.0, 0.94, 0.84 }, true)
        end
        for _, cid in ipairs(ctx.world.find_by_tag("candle")) do
            ctx.world.set_light(cid, CANDLE_BASE_DAY, { 1.0, 0.78, 0.52 }, true)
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

    -- Smooth organic candlelight flicker scaled by Day vs Night intensity
    local base_int = if NIGHT_MODE then CANDLE_BASE_NIGHT else CANDLE_BASE_DAY
    local candles = ctx.world.find_by_tag("candle")
    local t = ctx.sim_time
    for i, cid in ipairs(candles) do
        local phase = (i * 1.731) + (cid % 7) * 0.47
        local flicker = 1.0
            + 0.08 * math.sin(t * 7.2 + phase)
            + 0.05 * math.sin(t * 13.7 + phase * 1.9)
        ctx.world.set_light(cid, base_int * flicker, nil, true)
    end
end

return M
