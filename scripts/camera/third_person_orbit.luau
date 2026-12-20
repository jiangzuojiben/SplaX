-- SplaX Standard Logic-Layer Third-Person Orbit Camera (A Short Hike / Cinemachine Style)
--
-- Demonstrates SplaX's decoupled camera architecture:
-- - Engine provides orthogonal primitives (`CameraBodyMode::External`, `on_frame` + `on_late_frame`,
--   `ctx.camera.set_move_basis_yaw`, `ctx.camera.set_virtual_pose`, `ctx.world.sphere_cast`,
--   `ctx.input.is_cursor_locked`, `DebugDrawCategory::Camera`).
-- - All 3C feel, 3-Rig curves, Dead/Soft Zone, Lookahead, and SpringArm obstacle avoidance live
--   here in hot-reloadable Luau with all parameters exposed via `ScriptComp.params`.

local M = {}

local function num(v, fallback)
    if type(v) == "number" and v == v then
        return v
    end
    return fallback
end

local function clamp(v, lo, hi)
    if v < lo then
        return lo
    elseif v > hi then
        return hi
    end
    return v
end

local function damp(current, target, speed, dt)
    if speed <= 0 or dt <= 0 then
        return target
    end
    local alpha = 1 - math.exp(-speed * dt)
    return current + (target - current) * alpha
end

local function wrap_deg(deg)
    local r = deg % 360
    if r < 0 then
        r = r + 360
    end
    return r
end

local function eval_three_rig_scale(pitch_deg, min_p, max_p, top_scale, bot_scale)
    local mid = 0.5 * (min_p + max_p)
    if pitch_deg >= mid then
        local span = math.max(max_p - mid, 1.0)
        local t = clamp((pitch_deg - mid) / span, 0.0, 1.0)
        return 1.0 + (top_scale - 1.0) * (t * t)
    else
        local span = math.max(mid - min_p, 1.0)
        local t = clamp((mid - pitch_deg) / span, 0.0, 1.0)
        return 1.0 + (bot_scale - 1.0) * (t * t)
    end
end

local function resolve_target_entity(ctx, self)
    local p = ctx.params or {}
    local explicit_id = num(p.target_entity, 0)
    if explicit_id > 0 and ctx.world.get_pos(explicit_id) ~= nil then
        return explicit_id
    end
    if type(p.target_name) == "string" and p.target_name ~= "" then
        local found = ctx.world.find_by_name(p.target_name)
        if found ~= nil and ctx.world.get_pos(found) ~= nil then
            return found
        end
    end
    local tag = type(p.target_tag) == "string" and p.target_tag ~= "" and p.target_tag or "player"
    local tagged = ctx.world.find_by_tag(tag)
    if tagged ~= nil and tagged[1] ~= nil and ctx.world.get_pos(tagged[1]) ~= nil then
        return tagged[1]
    end
    return self.last_target_id
end

function M.on_ready(ctx, self)
    local p = ctx.params or {}
    self.yaw = wrap_deg(num(p.yaw_deg, 0.0))
    self.pitch = clamp(num(p.pitch_deg, 22.0), num(p.min_pitch_deg, -15.0), num(p.max_pitch_deg, 70.0))
    self.distance = clamp(num(p.distance, 6.5), num(p.min_distance, 2.0), num(p.max_distance, 14.0))
    self.arm_dist = self.distance
    self.fov = num(p.base_fov, 48.0)
    self.pivot = nil
    self.lookahead = { 0.0, 0.0, 0.0 }
    self.last_target_id = nil
    self.last_target_pos = nil
    self.input_consumed_this_frame = false
end

local function process_orbit_input(ctx, self)
    local p = ctx.params or {}
    local require_rmb = p.require_rmb ~= false
    local locked = ctx.input.is_cursor_locked()
    local rotating = locked or (not require_rmb) or ctx.input.mouse_pressed("right")

    if rotating then
        local md = ctx.input.mouse_delta()
        local dx = md and num(md[1], 0.0) or 0.0
        local dy = md and num(md[2], 0.0) or 0.0
        local sens_x = num(p.sensitivity_x, 0.22)
        local sens_y = num(p.sensitivity_y, 0.18)
        local min_p = num(p.min_pitch_deg, -15.0)
        local max_p = num(p.max_pitch_deg, 70.0)
        self.yaw = wrap_deg(self.yaw - dx * sens_x)
        self.pitch = clamp(self.pitch + dy * sens_y, min_p, max_p)
    end

    local wheel = num(ctx.input.mouse_wheel(), 0.0)
    if math.abs(wheel) > 1e-4 then
        local min_d = num(p.min_distance, 2.0)
        local max_d = num(p.max_distance, 14.0)
        local zoom_speed = num(p.zoom_speed, 0.75)
        self.distance = clamp(self.distance - wheel * zoom_speed, min_d, max_d)
    end
end

-- Pre-KCC frame hook: read look input early and publish movement basis yaw so WASD has 0-frame lag.
function M.on_frame(ctx, self, _dt)
    if self.yaw == nil then
        M.on_ready(ctx, self)
    end
    process_orbit_input(ctx, self)
    self.input_consumed_this_frame = true
    ctx.camera.set_move_basis_yaw(self.yaw)
end

-- Post-KCC / post-Animation, pre-CameraBrain hook: follow final world position, sphere-cast, and submit pose.
function M.on_late_frame(ctx, self, dt)
    if self.yaw == nil then
        M.on_ready(ctx, self)
    end
    if not self.input_consumed_this_frame then
        process_orbit_input(ctx, self)
        ctx.camera.set_move_basis_yaw(self.yaw)
    end
    self.input_consumed_this_frame = false

    local p = ctx.params or {}
    local target_id = resolve_target_entity(ctx, self)
    local target_pos = target_id ~= nil and ctx.world.get_pos(target_id) or nil

    local pivot_off_x = num(p.pivot_x, 0.0)
    local pivot_off_y = num(p.pivot_y, 1.15)
    local pivot_off_z = num(p.pivot_z, 0.0)

    local goal_pivot
    local vel = { 0.0, 0.0, 0.0 }
    if target_pos ~= nil then
        goal_pivot = {
            target_pos[1] + pivot_off_x,
            target_pos[2] + pivot_off_y,
            target_pos[3] + pivot_off_z,
        }
        if self.last_target_id ~= target_id then
            -- Target changed or newly bound: reset damping history to prevent velocity spikes.
            self.pivot = { goal_pivot[1], goal_pivot[2], goal_pivot[3] }
            self.lookahead = { 0.0, 0.0, 0.0 }
            self.last_target_id = target_id
            self.last_target_pos = { target_pos[1], target_pos[2], target_pos[3] }
        else
            local cvel = (ctx.char ~= nil and type(ctx.char.velocity) == "function")
                and ctx.char.velocity(target_id)
                or nil
            if cvel ~= nil then
                vel = { num(cvel[1], 0.0), num(cvel[2], 0.0), num(cvel[3], 0.0) }
            elseif self.last_target_pos ~= nil and dt > 1e-4 then
                vel = {
                    (target_pos[1] - self.last_target_pos[1]) / dt,
                    (target_pos[2] - self.last_target_pos[2]) / dt,
                    (target_pos[3] - self.last_target_pos[3]) / dt,
                }
            end
            self.last_target_pos = { target_pos[1], target_pos[2], target_pos[3] }
        end
    elseif self.pivot ~= nil then
        -- Target despawned: freeze last valid pivot and decay lookahead smoothly to zero.
        goal_pivot = { self.pivot[1], self.pivot[2], self.pivot[3] }
    else
        local own_pos = ctx.world.get_pos(ctx.owner) or { 0.0, 1.5, 0.0 }
        goal_pivot = { own_pos[1], own_pos[2], own_pos[3] }
        self.pivot = { goal_pivot[1], goal_pivot[2], goal_pivot[3] }
    end

    -- 1. Dead/Soft Zone vertical tracking + per-axis exponential damping
    local damp_xz = num(p.damping_xz, 12.0)
    local damp_y = num(p.damping_y, 7.0)
    local dead_y = num(p.dead_zone_y, 0.25)
    local soft_y = math.max(num(p.soft_zone_y, 1.1), dead_y + 0.05)

    local px = damp(self.pivot[1], goal_pivot[1], damp_xz, dt)
    local pz = damp(self.pivot[3], goal_pivot[3], damp_xz, dt)
    local py = self.pivot[2]
    local dy = goal_pivot[2] - py
    if math.abs(dy) > soft_y then
        py = goal_pivot[2] - (dy > 0 and soft_y or -soft_y)
    elseif math.abs(dy) > dead_y then
        local excess = (math.abs(dy) - dead_y) / (soft_y - dead_y)
        local target_y = goal_pivot[2] - (dy > 0 and dead_y or -dead_y)
        py = damp(py, target_y, damp_y * (0.4 + 1.4 * excess), dt)
    end
    self.pivot = { px, py, pz }

    -- 2. Velocity Lookahead (horizontal by default so jumping does not jerk pitch)
    local la_time = num(p.lookahead_time, 0.18)
    local la_max = num(p.lookahead_max, 1.2)
    local la_damp = num(p.lookahead_damping, 6.0)
    local gx = vel[1] * la_time
    local gz = vel[3] * la_time
    local glen = math.sqrt(gx * gx + gz * gz)
    if glen > la_max and glen > 1e-5 then
        local s = la_max / glen
        gx = gx * s
        gz = gz * s
    end
    self.lookahead[1] = damp(self.lookahead[1], gx, la_damp, dt)
    self.lookahead[3] = damp(self.lookahead[3], gz, la_damp, dt)

    local look_target = {
        self.pivot[1] + self.lookahead[1],
        self.pivot[2],
        self.pivot[3] + self.lookahead[3],
    }

    -- 3. 3-Rig FreeLook distance curve + speed breathing (zoom-out & FOV boost)
    local min_p = num(p.min_pitch_deg, -15.0)
    local max_p = num(p.max_pitch_deg, 70.0)
    local rig_scale = eval_three_rig_scale(
        self.pitch,
        min_p,
        max_p,
        num(p.rig_top_scale, 1.28),
        num(p.rig_bot_scale, 0.82)
    )
    local horiz_speed = math.sqrt(vel[1] * vel[1] + vel[3] * vel[3])
    local speed_t = clamp((horiz_speed - 1.5) / 6.5, 0.0, 1.0)
    local desired_dist = self.distance * rig_scale + speed_t * num(p.speed_zoom_out, 0.75)

    local yaw_rad = math.rad(self.yaw)
    local pitch_rad = math.rad(self.pitch)
    local cp = math.cos(pitch_rad)
    local sp = math.sin(pitch_rad)
    local sy = math.sin(yaw_rad)
    local cy = math.cos(yaw_rad)
    -- Unit vector from pivot toward eye (matches OrbitCamera convention)
    local arm_dir = { cp * sy, sp, cp * cy }

    -- 4. Logic-layer SpringArm via exact SDF + Terrain sphere_cast (ignoring target subtree & non-blocking tags)
    local probe_r = clamp(num(p.probe_radius, 0.24), 0.05, 1.0)
    local min_arm = clamp(num(p.min_arm_dist, 0.65), 0.2, desired_dist)
    local cast_opts = {
        ignore_subtrees = target_id ~= nil and { target_id } or {},
        ignore_tags = { "camera_ignore", "vfx", "foliage" },
    }
    local hit = ctx.world.sphere_cast(look_target, arm_dir, desired_dist, probe_r, cast_opts)
    local target_arm_dist = desired_dist
    local clipped = false
    if hit ~= nil and type(hit.distance) == "number" then
        clipped = true
        target_arm_dist = clamp(hit.distance - 0.05, min_arm, desired_dist)
    end
    local arm_speed = target_arm_dist < self.arm_dist and num(p.pull_in_speed, 28.0) or num(p.return_speed, 6.0)
    self.arm_dist = clamp(damp(self.arm_dist, target_arm_dist, arm_speed, dt), min_arm, desired_dist)

    local eye = {
        look_target[1] + arm_dir[1] * self.arm_dist,
        look_target[2] + arm_dir[2] * self.arm_dist,
        look_target[3] + arm_dir[3] * self.arm_dist,
    }

    local base_fov = num(p.base_fov, 48.0)
    local target_fov = clamp(base_fov + speed_t * num(p.speed_fov_boost, 6.0), 20.0, 120.0)
    self.fov = damp(self.fov, target_fov, 6.0, dt)

    -- 5. Submit resolved pose into CameraBrain (preserves priority arbitration, BlendTo & Trauma shake)
    ctx.camera.set_virtual_pose(ctx.owner, eye, look_target, self.fov, 0.0)

    if p.debug_draw == true then
        local arm_col = clipped and { 255, 110, 80, 255 } or { 95, 235, 185, 255 }
        ctx.debug.draw_line(look_target, eye, arm_col, 0.0, "camera")
        ctx.debug.draw_sphere(look_target, 0.12, { 255, 220, 90, 255 }, 0.0, "camera")
        if clipped and hit ~= nil and hit.pos ~= nil then
            ctx.debug.draw_sphere(hit.pos, probe_r, { 255, 90, 75, 255 }, 0.0, "camera")
        end
    end
end

return M
