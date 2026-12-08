--!strict
-- Cornell Box GI & PBR Showcase controller:
-- - `M`: Toggle Classic Matte Blocks <-> Mirror Chrome & Clearcoat Spheres
-- - `L`: Cycle lighting rig (Warm Tungsten Ceiling Rect -> Neutral 6500K Rect -> Grazing Spot)
-- - `1`..`3`: Switch camera views (`Cam_Classic_Front`, `Cam_Corner_Bounce`, `Cam_Low_Specular`)
-- - `P`: Toggle virtual pixel scale (`1x` <-> `2x`)
local M = {}

local SHOW_SPHERES = false
local LIGHT_MODE = 1
local PIXEL_SCALE = 1

local CAMERA_NAMES = {
    "Cam_Classic_Front",
    "Cam_Corner_Bounce",
    "Cam_Low_Specular",
}

local function apply_variant(ctx)
    local blocks = ctx.world.find_by_name("CornellBox_Blocks")
    local spheres = ctx.world.find_by_name("CornellBox_Spheres")
    if blocks ~= nil then
        ctx.world.set_active(blocks, not SHOW_SPHERES)
    end
    if spheres ~= nil then
        ctx.world.set_active(spheres, SHOW_SPHERES)
    end
end

local function apply_lighting(ctx)
    local ceiling = ctx.world.find_by_name("Ceiling_RectLight")
    local spot = ctx.world.find_by_name("Grazing_SpotLight")
    if LIGHT_MODE == 1 then
        if ceiling ~= nil then
            ctx.world.set_active(ceiling, true)
            ctx.world.set_light(ceiling, 4.8, { 1.0, 0.90, 0.74 }, true)
        end
        if spot ~= nil then
            ctx.world.set_active(spot, false)
        end
    elseif LIGHT_MODE == 2 then
        if ceiling ~= nil then
            ctx.world.set_active(ceiling, true)
            ctx.world.set_light(ceiling, 4.8, { 0.98, 0.99, 1.0 }, true)
        end
        if spot ~= nil then
            ctx.world.set_active(spot, false)
        end
    else
        if ceiling ~= nil then
            ctx.world.set_active(ceiling, true)
            ctx.world.set_light(ceiling, 1.2, { 0.85, 0.90, 1.0 }, true)
        end
        if spot ~= nil then
            ctx.world.set_active(spot, true)
            ctx.world.set_light(spot, 7.5, { 1.0, 0.92, 0.82 }, true)
        end
    end
end

function M.on_ready(ctx, _self)
    SHOW_SPHERES = false
    LIGHT_MODE = 1
    PIXEL_SCALE = 1
    ctx.debug.cvar_set("r.pixel_scale", PIXEL_SCALE)
    apply_variant(ctx)
    apply_lighting(ctx)
end

function M.on_frame(ctx, _self, _dt)
    if ctx.input.just_pressed("M") then
        SHOW_SPHERES = not SHOW_SPHERES
        apply_variant(ctx)
    end
    if ctx.input.just_pressed("L") then
        LIGHT_MODE = (LIGHT_MODE % 3) + 1
        apply_lighting(ctx)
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
