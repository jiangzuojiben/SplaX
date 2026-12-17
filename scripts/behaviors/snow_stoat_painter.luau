-- Snow-Spirit Little White Stoat Painter Controller
-- Upright Bipedal Walk (WASD) + Quadrupedal Bounding Run (Shift+WASD / Tab Toggle) + Space Jump + Paintbrush Painting
local M = {}

local PALETTE = {
    { name = "1: SAKURA PINK",   rgb = {255, 118, 168}, emissive = {1.00, 0.42, 0.66} },
    { name = "2: GLACIER CYAN",  rgb = {76,  224, 255}, emissive = {0.30, 0.88, 1.00} },
    { name = "3: SUNSET GOLD",   rgb = {255, 206, 78},  emissive = {1.00, 0.78, 0.25} },
    { name = "4: AURORA VIOLET", rgb = {182, 122, 255}, emissive = {0.72, 0.45, 1.00} },
    { name = "5: MINT EMERALD",  rgb = {88,  236, 168}, emissive = {0.32, 0.94, 0.66} },
    { name = "6: CRIMSON BERRY", rgb = {255, 92,  108}, emissive = {1.00, 0.34, 0.42} },
}

local MAX_PAINT_SPLATS = 6000

local function clamp(x, lo, hi)
    if x < lo then return lo end
    if x > hi then return hi end
    return x
end

local function lerp(a, b, t)
    return a + (b - a) * t
end

local function smoothstep(x)
    local c = clamp(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)
end

local function apply_hud(ctx, self)
    local p = PALETTE[self.color_idx]
    if self.brush_tip then
        ctx.world.set_color(self.brush_tip, p.rgb)
        ctx.world.set_emissive(self.brush_tip, 0.95, p.emissive)
    end
    local mode_tag = self.air_mode and "3D AIR" or "SNOW"
    local stance_tag = self.is_quad_stance and "4-LEG RUN" or (self.run_lock and "4-LEG READY" or "UPRIGHT WALK")
    ctx.ui.set_text(
        "stoat_palette_lbl",
        string.format("[%s] | %s | %s | SIZE %.2f | %d SPLATS", stance_tag, p.name, mode_tag, self.brush_size, self.stroke_count)
    )
    ctx.ui.set_color("stoat_color_swatch", { bg = { p.rgb[1], p.rgb[2], p.rgb[3], 255 } })
end

function M.on_ready(ctx, self)
    self.t = 0.0
    self.walk_phase = 0.0
    self.bound_phase = 0.0
    self.prev_bound_sin = 0.0
    self.run_blend = 0.0
    self.run_lock = false
    self.is_quad_stance = false
    self.swing_phase = 0.0
    self.swing_blend = 0.0
    self.was_grounded = true
    self.squash_y = 1.0
    self.color_idx = 1
    self.brush_size = 0.16
    self.air_mode = false
    self.write_idx = 0
    self.stroke_count = 0
    self.last_paint_pos = nil
    self.sparkle_cd = 0.0
    self.snow_puff_cd = 0.0
    self.painting_now = false

    -- Resolve articulated white stoat multi-segment spine, limbs, brush & canvas
    self.visual_root = ctx.world.find_by_name("StoatVisualRoot")
    self.hip_pivot   = ctx.world.find_by_name("StoatHipPivot")
    self.waist_pivot = ctx.world.find_by_name("StoatWaistPivot")
    self.chest_pivot = ctx.world.find_by_name("StoatChestPivot")
    self.neck_pivot  = ctx.world.find_by_name("StoatNeckPivot")
    self.head_pivot  = ctx.world.find_by_name("StoatHeadPivot")
    self.tail_base   = ctx.world.find_by_name("StoatTailBasePivot")
    self.tail_tip    = ctx.world.find_by_name("StoatTailTipPivot")
    self.sh_l        = ctx.world.find_by_name("StoatShoulderLPivot")
    self.sh_r        = ctx.world.find_by_name("StoatShoulderRPivot")
    self.leg_l       = ctx.world.find_by_name("StoatLegLPivot")
    self.leg_r       = ctx.world.find_by_name("StoatLegRPivot")
    self.brush_grip  = ctx.world.find_by_name("PaintbrushGripPivot")
    self.brush_tip   = ctx.world.find_by_name("PaintbrushTip")
    self.brush_trail = ctx.world.find_by_name("PaintbrushTrail")
    self.canvas      = ctx.world.find_by_name("SnowPaintCanvas")

    -- Collect stoat part IDs so paintbrush surface projection never accidentally paints her own fur
    self.self_parts = {}
    self.self_parts[ctx.owner] = true
    local part_names = {
        "StoatPelvisCsg", "StoatMidTorsoCsg", "StoatChestCsg", "StoatNeckCsg",
        "StoatHeadFurCsg", "StoatLegLCsg", "StoatLegRCsg", "StoatArmLCsg", "StoatArmRCsg",
        "StoatTailWhite", "StoatTailBlackTip", "PaintbrushHandle", "PaintbrushFerrule", "PaintbrushTip",
    }
    for _, nm in ipairs(part_names) do
        local eid = ctx.world.find_by_name(nm)
        if eid then
            self.self_parts[eid] = true
        end
    end

    if self.brush_trail then
        ctx.vfx.set_ribbon_emitting(self.brush_trail, false)
    end
    apply_hud(ctx, self)
    ctx.log("SnowStoatHero ready! WASD Upright Walk | Shift+WASD (or Tab) 4-Leg Run | Space Jump | LMB/J Paint | RMB Orbit.")
end

function M.on_physics_tick(ctx, self, dt)
    self.t = (self.t or 0.0) + dt
    local t = self.t

    -- 1. Palette, Brush & Run-Lock controls (1-6/C color, Q/E size, V Air/Snow, R clear, Tab 4-leg toggle)
    local hud_dirty = false
    for idx = 1, #PALETTE do
        if ctx.input.just_pressed(tostring(idx)) then
            self.color_idx = idx
            hud_dirty = true
        end
    end
    if ctx.input.just_pressed("c") then
        self.color_idx = (self.color_idx % #PALETTE) + 1
        hud_dirty = true
    end
    if ctx.input.just_pressed("q") then
        self.brush_size = clamp(self.brush_size - 0.03, 0.08, 0.34)
        hud_dirty = true
    end
    if ctx.input.just_pressed("e") then
        self.brush_size = clamp(self.brush_size + 0.03, 0.08, 0.34)
        hud_dirty = true
    end
    if ctx.input.just_pressed("v") then
        self.air_mode = not self.air_mode
        hud_dirty = true
    end
    if ctx.input.just_pressed("tab") then
        self.run_lock = not self.run_lock
        hud_dirty = true
    end
    if ctx.input.just_pressed("r") then
        if self.canvas then
            ctx.splat.set_active_count(self.canvas, 0)
        end
        self.write_idx = 0
        self.stroke_count = 0
        self.last_paint_pos = nil
        hud_dirty = true
    end

    -- 2. Read KCC physics state (WASD + Shift Sprint + Space Jump driven natively by CharacterControllerComp)
    local root_pos = ctx.world.get_pos(ctx.owner) or {0.0, 0.0, 0.0}
    local root_rot = ctx.world.get_rot(ctx.owner) or {0.0, 0.0, 0.0}
    local cstate = ctx.char.state(ctx.owner)
    local vx = cstate and cstate.vx or 0.0
    local vy = cstate and cstate.vy or 0.0
    local vz = cstate and cstate.vz or 0.0
    local grounded = (cstate == nil) and true or (cstate.grounded == true)
    local horiz_speed = cstate and cstate.speed or math.sqrt(vx * vx + vz * vz)

    -- Determine Dual-Stance Target:
    --   * Idle / Normal WASD Walk -> Upright Bipedal Posture (target_quad = 0.0)
    --   * Shift + WASD Sprint (or Tab Run-Lock while moving) -> Quadrupedal Bounding Gallop (target_quad = 1.0)
    local shift_held = ctx.input.is_pressed("shift") or ctx.input.is_pressed("shiftright")
    local is_moving = horiz_speed > 0.35
    local want_quad = is_moving and (shift_held or horiz_speed > 4.05 or self.run_lock)
    local target_quad = want_quad and 1.0 or 0.0
    local blend_rate = want_quad and 9.5 or 7.5
    self.run_blend = lerp(self.run_blend, target_quad, clamp(dt * blend_rate, 0.0, 1.0))
    local rb = smoothstep(self.run_blend)

    local quad_flag = rb > 0.5
    if quad_flag ~= self.is_quad_stance then
        self.is_quad_stance = quad_flag
        hud_dirty = true
    end

    -- Cute jump takeoff & snow-puff landing squash-and-stretch!
    if self.was_grounded and not grounded and vy > 2.0 then
        self.squash_y = 1.20
        ctx.world.spawn_particle_burst("SnowTakeoffPuff", { root_pos[1], root_pos[2] + 0.06, root_pos[3] }, {238, 248, 255}, 12, 0.28, 0.45)
    elseif not self.was_grounded and grounded then
        self.squash_y = 0.80
        ctx.world.spawn_particle_burst("SnowLandingPuff", { root_pos[1], root_pos[2] + 0.05, root_pos[3] }, {242, 250, 255}, 16, 0.34, 0.50)
    end
    self.was_grounded = grounded
    self.squash_y = lerp(self.squash_y, 1.0, clamp(dt * 12.0, 0.0, 1.0))

    -- 3. Paintbrush Swing Input (Left Mouse Button or J / F key)
    local paint_held = ctx.input.mouse_pressed(0) or ctx.input.is_pressed("j") or ctx.input.is_pressed("f")
    if paint_held then
        self.swing_blend = lerp(self.swing_blend, 1.0, clamp(dt * 18.0, 0.0, 1.0))
        self.swing_phase = self.swing_phase + dt * 9.8
    else
        self.swing_blend = lerp(self.swing_blend, 0.0, clamp(dt * 10.0, 0.0, 1.0))
        self.last_paint_pos = nil
    end

    if self.brush_trail and (paint_held ~= self.painting_now) then
        ctx.vfx.set_ribbon_emitting(self.brush_trail, paint_held)
        self.painting_now = paint_held
    end

    -- 4. Dual-Stance Procedural Kinematics (Upright Bipedal Walk <-> Quadrupedal Bounding Gallop)
    local walk_norm = clamp(horiz_speed / 3.2, 0.0, 1.15)
    local run_norm  = clamp(horiz_speed / 6.8, 0.25, 1.25)
    self.walk_phase  = self.walk_phase  + dt * (2.2 + walk_norm * 9.8)
    self.bound_phase = self.bound_phase + dt * (5.0 + run_norm * 10.8)

    local wp = self.walk_phase
    local bp = self.bound_phase
    local bound_sin = math.sin(bp)
    local bound_cos = math.cos(bp)
    local sw_sin = math.sin(self.swing_phase)
    local sw_cos = math.cos(self.swing_phase)
    local sb = self.swing_blend

    -- Emit crisp snow puffs behind hind paws on every bounding push-off stroke!
    self.snow_puff_cd = math.max(0.0, self.snow_puff_cd - dt)
    if grounded and rb > 0.65 and self.prev_bound_sin <= 0.2 and bound_sin > 0.2 and self.snow_puff_cd <= 0.0 then
        self.snow_puff_cd = 0.16
        local yaw_r = math.rad(root_rot[2] or 0.0)
        local back_x = root_pos[1] - math.sin(yaw_r) * 0.26
        local back_z = root_pos[3] - math.cos(yaw_r) * 0.26
        ctx.world.spawn_particle_burst("SnowGallopPuff", { back_x, root_pos[2] + 0.04, back_z }, {238, 247, 255}, 8, 0.22, 0.36)
    end
    self.prev_bound_sin = bound_sin

    -- Visual root: hop arc + slight backward Z-centering when horizontal so turning pivots cleanly mid-body!
    local upright_hop = grounded and (math.abs(math.sin(wp)) * 0.042 * walk_norm + math.sin(t * 2.5) * 0.008) or 0.04
    local quad_hop    = grounded and (math.max(0.0, bound_sin) * 0.145 * run_norm) or 0.06
    local hop_y       = lerp(upright_hop, quad_hop, rb)
    local root_z_off  = lerp(0.0, -0.24, rb)
    local air_pitch   = grounded and 0.0 or clamp(-vy * 2.6, -18.0, 20.0)
    local root_roll   = lerp(math.cos(wp) * 3.8 * walk_norm, math.cos(bp * 0.5) * 2.4 * run_norm, rb)
                        - sw_sin * 5.0 * sb

    local sy = self.squash_y
    local sxz = 1.0 / math.sqrt(math.max(sy, 0.45))
    if self.visual_root then
        ctx.world.set_transform(self.visual_root, {
            pos = { 0.0, hop_y, root_z_off },
            rot_deg = { air_pitch, 0.0, root_roll },
            scale = { sxz, sy, sxz },
        })
    end

    -- Multi-segment undulating spine!
    -- Upright walk: tall graceful vertical snow column (Hip ~3 deg, Waist ~1 deg, Chest ~2 deg)
    -- 4-Leg gallop: horizontal flexible arch-and-extend wave (Hip ~76 deg, Waist flex +/-20 deg, Chest counter-flex!)
    -- When painting while running, she raises her chest up ~26 deg so her right paw sweeps cleanly!
    local paint_rear = sb * rb * 26.0

    local hip_pitch_up   = 3.0 * walk_norm + math.sin(t * 2.2) * 1.4 + sw_cos * 4.0 * sb
    local hip_pitch_quad = 76.0 - bound_cos * 12.0 * run_norm - paint_rear * 0.35
    local hip_pitch      = lerp(hip_pitch_up, hip_pitch_quad, rb)
    local hip_yaw        = lerp(math.sin(wp) * 4.5 * walk_norm, math.sin(bp * 0.5) * 3.0 * run_norm, rb)
    if self.hip_pivot then
        ctx.world.set_rot(self.hip_pivot, { hip_pitch, hip_yaw, 0.0 })
    end

    local waist_pitch_up   = 1.5 * walk_norm + math.sin(t * 2.6) * 1.2
    local waist_pitch_quad = 4.0 + bound_sin * 20.0 * run_norm - paint_rear * 0.45
    local waist_pitch      = lerp(waist_pitch_up, waist_pitch_quad, rb)
    local waist_yaw        = lerp(-math.sin(wp) * 3.0 * walk_norm, 0.0, rb) + sw_sin * 10.0 * sb
    if self.waist_pivot then
        ctx.world.set_rot(self.waist_pivot, { waist_pitch, waist_yaw, 0.0 })
    end

    local chest_pitch_up   = 2.0 * walk_norm + sw_cos * 5.0 * sb
    local chest_pitch_quad = 2.0 + bound_sin * 14.0 * run_norm - paint_rear * 0.55
    local chest_pitch      = lerp(chest_pitch_up, chest_pitch_quad, rb)
    local chest_yaw        = sw_sin * 14.0 * sb
    if self.chest_pivot then
        ctx.world.set_rot(self.chest_pivot, { chest_pitch, chest_yaw, 0.0 })
    end

    -- Sum spine pitch so Neck & Head counter-pitch cleanly to look brightly forward during 4-leg gallop!
    local spine_pitch = hip_pitch + waist_pitch + chest_pitch

    local neck_pitch_up   = 3.0 - walk_norm * 2.0 + math.sin(t * 2.4) * 1.8
    local neck_pitch_quad = -(spine_pitch * 0.66) + 4.0 - bound_sin * 8.0 * run_norm
    local neck_pitch      = lerp(neck_pitch_up, neck_pitch_quad, rb)
    local neck_yaw        = math.sin(t * 1.35) * 5.0 * (1.0 - sb) * (1.0 - rb) + sw_sin * 8.0 * sb
    if self.neck_pivot then
        ctx.world.set_rot(self.neck_pivot, { neck_pitch, neck_yaw, 0.0 })
    end

    -- Cute alert mustelid head tilts & bright forward gaze
    local head_pitch_up   = math.sin(t * 2.6) * 2.5 - walk_norm * 3.0 + 4.0 * sb
    local head_pitch_quad = -(spine_pitch + neck_pitch) + 5.0 - bound_cos * 4.0 * run_norm
    local head_pitch      = lerp(head_pitch_up, head_pitch_quad, rb)
    local head_yaw        = math.sin(t * 1.65) * 7.5 * (1.0 - sb) * (1.0 - rb) + sw_sin * 12.0 * sb
    local head_roll       = lerp(math.sin(t * 1.1) * 4.5 * (1.0 - walk_norm * 0.5) + math.cos(wp) * 3.5 * walk_norm, 0.0, rb)
                            + sw_cos * 5.0 * sb
    if self.head_pivot then
        ctx.world.set_rot(self.head_pivot, { head_pitch, head_yaw, head_roll })
    end

    -- Hind Legs:
    --   * Upright Walk: crisp alternating bipedal steps (+/- 28 deg)
    --   * 4-Leg Gallop: counter-rotate HipPitch (-76 deg) + paired powerful rear bounding kicks!
    local walk_stride = grounded and (math.sin(wp) * 28.0 * walk_norm) or 18.0
    local hind_kick_l = -hip_pitch + (grounded and (-4.0 + bound_cos * 42.0 * run_norm) or 34.0)
    local hind_kick_r = -hip_pitch + (grounded and (-4.0 + math.cos(bp - 0.35) * 42.0 * run_norm) or 28.0)
    if self.leg_l then
        ctx.world.set_rot(self.leg_l, { lerp(walk_stride, hind_kick_l, rb), 0.0, 0.0 })
    end
    if self.leg_r then
        ctx.world.set_rot(self.leg_r, { lerp(-walk_stride, hind_kick_r, rb), 0.0, 0.0 })
    end

    -- Left Front Arm:
    --   * Upright Walk: tucked cutely at chest height (frame_010!) with subtle playful swing
    --   * 4-Leg Gallop: reaches smoothly down & forward onto the snow in counter-phase to hind legs!
    local arm_l_up_p   = -46.0 - walk_stride * 0.35 + math.sin(t * 2.5) * 3.0
    local arm_l_quad_p = -spine_pitch + (grounded and (-10.0 - bound_cos * 44.0 * run_norm) or -36.0)
    if self.sh_l then
        ctx.world.set_rot(self.sh_l, {
            lerp(arm_l_up_p, arm_l_quad_p, rb),
            lerp(-10.0, 0.0, rb),
            lerp(10.0, 2.0, rb),
        })
    end

    -- Right Front Arm (Paintbrush Arm!):
    --   * Upright Walk: holds the walnut/brass paintbrush cheerfully angled slightly outward to her right
    --   * 4-Leg Gallop: bounds rhythmically on the snow with brush swept sleekly back;
    --     lifts immediately into a broad joyous brushstroke arc whenever LMB/J/F is held!
    local arm_r_up_p   = -40.0 + walk_stride * 0.30 + math.sin(t * 2.3) * 3.5
    local arm_r_quad_p = -spine_pitch + (grounded and (-10.0 - math.cos(bp - 0.32) * 44.0 * run_norm) or -32.0)
    local base_r_p     = lerp(arm_r_up_p, arm_r_quad_p, rb)
    local base_r_y     = lerp(-16.0, 0.0, rb)
    local base_r_r     = lerp(-14.0, -3.0, rb)

    local paint_r_p = lerp(-56.0, -spine_pitch - 32.0, rb) + sw_cos * 28.0
    local paint_r_y = sw_sin * 56.0
    local paint_r_r = -14.0 - sw_sin * 22.0

    local arm_r_p = lerp(base_r_p, paint_r_p, sb)
    local arm_r_y = lerp(base_r_y, paint_r_y, sb)
    local arm_r_r = lerp(base_r_r, paint_r_r, sb)
    if self.sh_r then
        ctx.world.set_rot(self.sh_r, { arm_r_p, arm_r_y, arm_r_r })
    end

    -- Paintbrush Grip orientation (outward-upward when walking, swept sleekly UP-BACK clear of snow when galloping!)
    local grip_p = lerp(lerp(42.0, -68.0, rb), 68.0 + sw_cos * 14.0, sb)
    local grip_y = lerp(lerp(18.0, 12.0, rb), sw_sin * 16.0, sb)
    local grip_r = lerp(lerp(36.0, 34.0, rb), -10.0 - sw_sin * 12.0, sb)
    if self.brush_grip then
        ctx.world.set_rot(self.brush_grip, { grip_p, grip_y, grip_r })
    end

    -- Iconic Black-Tipped Ermine Tail (graceful low sweep when upright, streaming high & wavy when bounding!)
    local tail_base_p = lerp(10.0 + math.cos(wp) * 6.0 * walk_norm, -hip_pitch + 14.0 - bound_sin * 16.0 * run_norm, rb)
    local tail_base_y = math.sin(t * 4.4 + wp * 0.4) * (12.0 + walk_norm * 14.0 + rb * 10.0 + sb * 12.0)
    if self.tail_base then
        ctx.world.set_rot(self.tail_base, { tail_base_p, tail_base_y, 0.0 })
    end
    if self.tail_tip then
        local tip_p = lerp(6.0, 12.0 + bound_cos * 18.0 * run_norm, rb)
        local tip_y = math.sin(t * 4.4 + wp * 0.4 - 0.9) * (14.0 + rb * 14.0 + sb * 10.0)
        ctx.world.set_rot(self.tail_tip, { tip_p, tip_y, 0.0 })
    end

    -- 5. Compute World-Space Paintbrush Tip & Stamp Vivid 3D Paint Splats!
    if paint_held and self.canvas then
        local yaw_rad = math.rad(root_rot[2] or 0.0)
        local sin_y = math.sin(yaw_rad)
        local cos_y = math.cos(yaw_rad)

        -- Local sweeping brush-tip position in front of the white stoat (+Z forward, -X right paw)
        local swing_ang = math.rad(arm_r_y)
        local reach = lerp(0.68, 0.82, rb)
        local local_x = -0.14 + math.sin(swing_ang) * reach * 0.86
        local local_z = lerp(0.28, 0.48, rb) + math.cos(swing_ang) * reach * 0.78
        local base_h  = lerp(0.56, 0.34, rb) + hop_y
        local local_y = base_h + (self.air_mode and (0.34 + math.sin(self.swing_phase * 2.0) * 0.22) or (0.08 + sw_cos * 0.16))

        local tip_x = root_pos[1] + local_x * cos_y + local_z * sin_y
        local tip_y = root_pos[2] + local_y
        local tip_z = root_pos[3] - local_x * sin_y + local_z * cos_y

        local paint_pos = { tip_x, tip_y, tip_z }
        local paint_norm = { 0.0, 1.0, 0.0 }
        local paint_scale = { self.brush_size, self.brush_size * 0.34, self.brush_size }

        if not self.air_mode then
            -- Start forward ray just outside the stoat's snout so we only hit external canvases/snowmen!
            local hit_fwd = ctx.world.raycast(
                { root_pos[1] + sin_y * 0.45, root_pos[2] + 0.56, root_pos[3] + cos_y * 0.45 },
                { sin_y, -0.10, cos_y },
                1.15
            )
            if hit_fwd and not self.self_parts[hit_fwd.entity] and hit_fwd.distance < 1.10 and math.abs(hit_fwd.normal[2]) < 0.75 then
                paint_pos = {
                    hit_fwd.pos[1] + hit_fwd.normal[1] * 0.045,
                    clamp(tip_y, hit_fwd.pos[2] - 0.38, hit_fwd.pos[2] + 0.48),
                    hit_fwd.pos[3] + hit_fwd.normal[3] * 0.045,
                }
                paint_norm = hit_fwd.normal
                paint_scale = { self.brush_size * 0.85, self.brush_size * 0.85, self.brush_size * 0.85 }
            else
                local hit_down = ctx.world.raycast({ tip_x, tip_y + 0.75, tip_z }, { 0.0, -1.0, 0.0 }, 2.2)
                if hit_down and not self.self_parts[hit_down.entity] and (tip_y - hit_down.pos[2]) < 0.90 then
                    paint_pos = {
                        hit_down.pos[1] + hit_down.normal[1] * 0.032,
                        hit_down.pos[2] + hit_down.normal[2] * 0.032,
                        hit_down.pos[3] + hit_down.normal[3] * 0.032,
                    }
                    paint_norm = hit_down.normal
                    paint_scale = { self.brush_size, self.brush_size * 0.28, self.brush_size }
                else
                    paint_scale = { self.brush_size * 0.78, self.brush_size * 0.78, self.brush_size * 0.78 }
                end
            end
        else
            paint_scale = { self.brush_size * 0.82, self.brush_size * 0.82, self.brush_size * 0.82 }
        end

        local should_stamp = false
        local dist = 0.0
        if self.last_paint_pos == nil then
            should_stamp = true
        else
            local dx = paint_pos[1] - self.last_paint_pos[1]
            local dy = paint_pos[2] - self.last_paint_pos[2]
            local dz = paint_pos[3] - self.last_paint_pos[3]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist >= self.brush_size * 0.34 then
                should_stamp = true
            end
        end

        if should_stamp then
            local p = PALETTE[self.color_idx]
            local steps = 1
            if self.last_paint_pos ~= nil and dist < 1.6 then
                steps = math.max(1, math.min(6, math.floor(dist / (self.brush_size * 0.32))))
            end
            local batch = {}
            for s = 1, steps do
                local alpha = s / steps
                local px = self.last_paint_pos and lerp(self.last_paint_pos[1], paint_pos[1], alpha) or paint_pos[1]
                local py = self.last_paint_pos and lerp(self.last_paint_pos[2], paint_pos[2], alpha) or paint_pos[2]
                local pz = self.last_paint_pos and lerp(self.last_paint_pos[3], paint_pos[3], alpha) or paint_pos[3]
                local jitter = self.brush_size * 0.14
                local ang = (self.write_idx + s) * 2.39996
                local jx = math.cos(ang) * jitter
                local jz = math.sin(ang) * jitter
                local shade = 0.92 + 0.14 * math.sin(ang * 1.7)
                local cr = clamp(math.floor(p.rgb[1] * shade), 0, 255)
                local cg = clamp(math.floor(p.rgb[2] * shade), 0, 255)
                local cb = clamp(math.floor(p.rgb[3] * shade), 0, 255)
                table.insert(batch, {
                    pos = { px + jx, py, pz + jz },
                    scale = paint_scale,
                    color = { cr, cg, cb },
                    opacity = 0.96,
                    normal = paint_norm,
                    footprint = 1,
                })
            end

            local write_off = self.write_idx % MAX_PAINT_SPLATS
            if write_off + #batch > MAX_PAINT_SPLATS then
                write_off = 0
                self.write_idx = 0
            end
            ctx.splat.update_range(self.canvas, write_off, batch)
            self.write_idx = self.write_idx + #batch
            self.stroke_count = self.stroke_count + #batch
            self.last_paint_pos = paint_pos
            hud_dirty = true

            self.sparkle_cd = self.sparkle_cd - dt
            if self.sparkle_cd <= 0.0 then
                self.sparkle_cd = 0.09
                ctx.world.spawn_particle_burst("PaintSparkle", paint_pos, p.rgb, 6, 0.22, 0.38)
            end
        end
    end

    if hud_dirty then
        apply_hud(ctx, self)
    end
end

return M
