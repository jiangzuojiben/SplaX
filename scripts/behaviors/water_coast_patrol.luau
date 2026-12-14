--!strict
-- Water Coast Showcase patrol boat & multi-camera controller:
-- - Cruises the buoyant `PatrolBoat` smoothly around the coastal island bay in Play mode
-- - Emits directional bow & stern V-shaped Kelvin wake impulses via `ctx.water.inject_wave`
-- - `1`..`3`: Switch showcase cameras (`MainCamera`, `Cam_HarborPier`, `Cam_UnderwaterSplit`)
-- - `P`: Toggle virtual pixel scale (`1x` <-> `2x`)

local M = {}

local CAMERA_NAMES = {
    "MainCamera",
    "Cam_HarborPier",
    "Cam_UnderwaterSplit",
}

local function num_param(ctx: any, key: string, default_val: number): number
    local v = ctx.params[key]
    if type(v) == "number" then
        return v
    end
    return default_val
end

function M.on_ready(ctx: any, self: { [string]: any })
    self.angle = num_param(ctx, "start_angle", 0.55)
    self.wake_accum = 0.0
    self.pixel_scale = 1
end

function M.on_frame(ctx: any, self: { [string]: any }, dt: number)
    local cx = num_param(ctx, "center_x", 0.0)
    local cz = num_param(ctx, "center_z", 0.0)
    local rx = num_param(ctx, "radius_x", 66.0)
    local rz = num_param(ctx, "radius_z", 58.0)
    local omega = num_param(ctx, "angular_speed", 0.13)

    local angle: number = (self.angle or 0.55) + omega * dt
    self.angle = angle

    local cos_a = math.cos(angle)
    local sin_a = math.sin(angle)
    local bx = cx + rx * cos_a
    local bz = cz + rz * sin_a

    -- Tangent velocity vector normalized to unit heading on XZ
    local tx = -rx * sin_a
    local tz = rz * cos_a
    local t_len = math.sqrt(tx * tx + tz * tz)
    local dir_x = if t_len > 1e-4 then tx / t_len else 1.0
    local dir_z = if t_len > 1e-4 then tz / t_len else 0.0
    local yaw_deg = math.deg(math.atan2(dir_x, dir_z))

    local boat_id = ctx.owner
    local pos = ctx.world.get_pos(boat_id)
    local cur_y = if pos ~= nil then pos[2] else 0.05
    ctx.world.set_pos(boat_id, { bx, cur_y, bz })

    local rot = ctx.world.get_rot(boat_id)
    local pitch = if rot ~= nil then rot[1] else 0.0
    local roll = if rot ~= nil then rot[3] else 0.0
    ctx.world.set_rot(boat_id, { pitch, yaw_deg, roll })

    -- Periodic bow + port/starboard Kelvin chevron Wave Particles
    local accum: number = (self.wake_accum or 0.0) + dt
    if accum >= 0.05 then
        accum = accum - 0.05
        local bow_x = bx + dir_x * 2.15
        local bow_z = bz + dir_z * 2.15
        ctx.water.inject_wave(bow_x, bow_z, 1.05, 0.30, dir_x, dir_z)

        -- Subtle diverging stern chevrons
        local right_x = -dir_z
        local right_z = dir_x
        local stern_x = bx - dir_x * 1.45
        local stern_z = bz - dir_z * 1.45
        ctx.water.inject_wave(
            stern_x + right_x * 0.85,
            stern_z + right_z * 0.85,
            0.80,
            0.18,
            dir_x * 0.45 + right_x * 0.89,
            dir_z * 0.45 + right_z * 0.89
        )
        ctx.water.inject_wave(
            stern_x - right_x * 0.85,
            stern_z - right_z * 0.85,
            0.80,
            0.18,
            dir_x * 0.45 - right_x * 0.89,
            dir_z * 0.45 - right_z * 0.89
        )
    end
    self.wake_accum = accum

    -- Showcase camera quick switching (1..3) and pixel-scale toggle (P)
    for idx, cam_name in ipairs(CAMERA_NAMES) do
        if ctx.input.just_pressed(tostring(idx)) then
            local cam_id = ctx.world.find_by_name(cam_name)
            if cam_id ~= nil then
                ctx.camera.set_active(cam_id)
            end
        end
    end

    if ctx.input.just_pressed("P") then
        local ps: number = if self.pixel_scale == 2 then 1 else 2
        self.pixel_scale = ps
        ctx.debug.cvar_set("r.pixel_scale", ps)
    end
end

return M
