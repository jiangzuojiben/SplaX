//! Playable Showcase Preset: **Snow-Spirit Little White Stoat Painter** (`snow_stoat_painter`).
//!
//! Features:
//! - Fine-sculpted, reference-faithful winter white stoat (*Mustela erminea* — `SnowStoatHero`) built
//!   with smooth-CSG velvety snow-white fur, multi-segment articulated spine (`Hip -> Waist -> Chest ->
//!   Neck -> Head`), streamlined wedge head, wide-set glossy obsidian bead eyes, dainty dark berry-rose
//!   button nose, `SmoothSubtract`-cupped rounded white ears with pale blush-cream inner linings, fine
//!   snow-white whiskers, nimble paws with tiny dark toe/claw accents, iconic black-tipped ermine tail,
//!   and a finely carved walnut/brass miniature artist paintbrush dipped in glowing live-palette paint.
//! - Authentic Dual-Stance Locomotion (`scripts/behaviors/snow_stoat_painter.luau`):
//!   - **Idle / Normal `WASD` Walk**: Graceful **upright bipedal posture** (front paws tucked cutely at
//!     chest height, right paw holding the paintbrush, nimble alternating upright toddle steps).
//!   - **`Shift + WASD` Sprint (or `Tab` Run-Lock)**: Smooth transition into an aerodynamic **quadrupedal
//!     bounding snow-gallop** with undulating multi-segment spine arch, counter-pitched neck/head looking
//!     brightly forward, reaching front legs, powerful hind-leg push-offs with snow puffs, and streaming
//!     black-tipped tail!
//! - ***A Short Hike* + Unity Cinemachine** Third-Person Camera (`CameraBodyMode::third_person_short_hike`):
//!   spacious 8.5m framing, Dead/Soft Zone Framing Transposer, per-axis X/Y/Z damping, velocity Lookahead,
//!   3-Rig FreeLook pitch-to-distance curve, sprint zoom/FOV boost, elevation pull-back, subtree-aware
//!   SpringArm anti-clipping, and full live Scene 3D trajectory + RunTime Game Guides debuggability.
//! - Real-time 60 FPS GPU Paintbrush Painting (`SnowPaintCanvas`, 6,000-splat `DynamicSplatComp`,
//!   luminous `RibbonTrailComp`, 6-color winter palette, Snow/Surface vs. 3D Air stroke toggle).

use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_cinematics::{
    CameraAimMode, CameraBodyMode, CameraBrainComp, CameraLensDef, SpringArmConfig,
    VirtualCameraComp,
};
use engine_core::camera::{OrbitCamera, ProjectionMode};
use engine_render_config::render_settings::{
    FootprintShape, RenderSettings, StylizationPipelineMode, TonemapperKind,
};
use engine_ecs::components::{
    CsgGroupComp, DirectionalLightComp, DynamicSplatComp, EntityId, PointLightComp, ScriptComp,
    SkyLightComp, Transform,
};
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_gameplay::{CharacterControlMode, CharacterControllerComp};
use engine_input::PlayerInputComp;
use engine_splat::components::MaterialPaletteMode;
use engine_splat::proc_generators::{
    CanopyStyle, GeoFormComp, GeoFormKind, VegetationComp, VegetationKind,
};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_ui::{UiAnchor, UiCanvasComp, UiNode, UiNodeKind};
use engine_vfx::RibbonTrailComp;
use glam::Vec3;

/// Canonical Luau module name for `SNOW_STOAT_PAINTER_LUAU` (registered in `demo_scripts.rs`).
pub const SNOW_STOAT_PAINTER_MODULE: &str = "behaviors/snow_stoat_painter";

/// Playable Luau behavior driving the reference-faithful Snow-Spirit White Stoat's dual-stance
/// locomotion (**Upright Bipedal Walk** vs. **Quadrupedal Bounding Run**), joyous paintbrush swing
/// arc in both stances, 6-color winter palette switching, and real-time 3D GPU splat painting.
pub const SNOW_STOAT_PAINTER_LUAU: &str = r#"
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
"#;

fn snow_mat(color: [u8; 3], roughness: f32, outline_group: u16) -> PixelMaterialComp {
    PixelMaterialComp {
        color,
        palette_mode: MaterialPaletteMode::TrueColor,
        footprint: FootprintShape::SoftGaussian,
        roughness,
        metallic: 0.0,
        opacity: 0.99,
        color_noise: 0.025,
        subsurface_color: [206, 232, 255],
        subsurface_opacity: 0.34,
        outline_group_id: outline_group,
        ..Default::default()
    }
}

fn fur_mat(color: [u8; 3]) -> PixelMaterialComp {
    PixelMaterialComp {
        color,
        palette_mode: MaterialPaletteMode::TrueColor,
        footprint: FootprintShape::SoftGaussian,
        roughness: 0.66,
        metallic: 0.0,
        opacity: 1.0,
        color_noise: 0.018,
        subsurface_color: [212, 234, 255],
        subsurface_opacity: 0.32,
        outline_group_id: 10,
        ..Default::default()
    }
}

fn sdf_part(shape: SdfShape, res: f32) -> ProceduralSdfComp {
    ProceduralSdfComp {
        shape,
        op: CsgOp::Union,
        modifiers: Vec::new(),
        res_override: Some(res),
        splat_scale: 1.08,
        anisotropy: 0.16,
        jitter: 0.08,
    }
}

fn csg_child(shape: SdfShape, op: CsgOp, res: f32) -> ProceduralSdfComp {
    ProceduralSdfComp {
        shape,
        op,
        modifiers: Vec::new(),
        res_override: Some(res),
        splat_scale: 1.24,
        anisotropy: 0.12,
        jitter: 0.05,
    }
}

fn spawn_claw_tips(
    world: &mut GameWorld,
    parent: EntityId,
    prefix: &str,
    y: f32,
    z: f32,
    spread_x: f32,
) {
    let claw_mat = PixelMaterialComp {
        color: [28, 24, 30],
        palette_mode: MaterialPaletteMode::TrueColor,
        footprint: FootprintShape::HardDisc,
        roughness: 0.30,
        outline_group_id: 12,
        ..Default::default()
    };
    for (i, dx) in [-spread_x, 0.0f32, spread_x].iter().enumerate() {
        let z_off = if i == 1 { 0.004 } else { 0.0 };
        spawn_sample(
            world,
            SampleBlueprint {
                name: format!("{prefix}_{}", i + 1),
                parent: Some(parent),
                transform: Transform {
                    pos: [*dx, y, z + z_off],
                    ..Default::default()
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::Ellipsoid {
                        radii: [0.0056, 0.0048, 0.0082],
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    res_override: Some(0.005),
                    splat_scale: 0.85,
                    anisotropy: 0.12,
                    jitter: 0.04,
                }),
                material: Some(claw_mat.clone()),
                ..Default::default()
            },
        );
    }
}

/// Spawn the complete reference-faithful articulated **Snow-Spirit Little White Stoat**
/// (`SnowStoatHero`) with multi-segment spine (`Hip -> Waist -> Chest -> Neck -> Head`),
/// smooth-CSG silky white fur, glossy obsidian bead eyes, dark berry-rose nose, cupped white/blush
/// ears, fine snow-white whiskers, dark paw toe-tips, black-tipped ermine tail, and walnut/brass
/// artist paintbrush + luminous ribbon trail. Returns the root `EntityId`.
pub fn spawn_snow_stoat_rig(world: &mut GameWorld, origin: [f32; 3]) -> EntityId {
    // Root controller entity (`foot_pos` at local y = 0.0, +Z forward, -X right paw)
    // move_speed = 3.2 (upright walk), sprint_multiplier = 2.25 (~7.2 m/s 4-leg snow gallop!)
    let stoat_root = spawn_sample(
        world,
        SampleBlueprint {
            name: "SnowStoatHero".into(),
            tags: vec!["player".into(), "hero".into(), "snow_stoat".into()],
            transform: Transform {
                pos: origin,
                ..Default::default()
            },
            character_controller: Some(CharacterControllerComp {
                enabled: true,
                control_mode: CharacterControlMode::PlayerInput,
                radius: 0.24,
                height: 1.08,
                move_speed: 3.2,
                sprint_multiplier: 2.25,
                acceleration: 30.0,
                air_control: 0.58,
                gravity: 21.0,
                jump_speed: 8.6,
                max_slope_deg: 50.0,
                step_height: 0.42,
                ground_snap_dist: 0.26,
                coyote_time: 0.15,
                jump_buffer_time: 0.15,
                turn_speed_deg: 720.0,
                auto_drive_anim: false,
                interact_chemistry: true,
                emit_terrain_trails: true,
                ..Default::default()
            }),
            player_input: Some(PlayerInputComp {
                player_index: 0,
                auto_possess: true,
                ..Default::default()
            }),
            script: Some(ScriptComp {
                script_path: SNOW_STOAT_PAINTER_MODULE.into(),
                enabled: true,
                params: Default::default(),
            }),
            ..Default::default()
        },
    );

    // Visual root (drives lively hop bounce, squash-and-stretch & 4-leg body centering)
    let visual_root = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatVisualRoot".into(),
            parent: Some(stoat_root),
            tags: vec!["stoat_part".into()],
            ..Default::default()
        },
    );

    // ─────────────────────────── 1. Hip Pivot & Plush Pelvis / Haunches ───────────────────────────
    let hip_pivot = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatHipPivot".into(),
            parent: Some(visual_root),
            transform: Transform {
                pos: [0.0, 0.22, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    let pelvis_csg = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatPelvisCsg".into(),
            parent: Some(hip_pivot),
            csg_group: Some(CsgGroupComp {
                resolution: Some(0.014),
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatPelvisCore".into(),
            parent: Some(pelvis_csg),
            transform: Transform {
                pos: [0.0, 0.095, -0.002],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::Capsule {
                    radius: 0.116,
                    half_height: 0.110,
                },
                CsgOp::Union,
                0.013,
            )),
            material: Some(fur_mat([250, 252, 255])),
            ..Default::default()
        },
    );
    for (name, sx) in [("StoatHaunchL", 0.060f32), ("StoatHaunchR", -0.060f32)] {
        spawn_sample(
            world,
            SampleBlueprint {
                name: name.into(),
                parent: Some(pelvis_csg),
                transform: Transform {
                    pos: [sx, 0.032, -0.016],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Ellipsoid {
                        radii: [0.076, 0.095, 0.088],
                    },
                    CsgOp::SmoothUnion { k: 0.048 },
                    0.013,
                )),
                material: Some(fur_mat([249, 251, 255])),
                ..Default::default()
            },
        );
    }
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatBellyLower".into(),
            parent: Some(pelvis_csg),
            transform: Transform {
                pos: [0.0, 0.092, 0.042],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::Ellipsoid {
                    radii: [0.098, 0.125, 0.082],
                },
                CsgOp::SmoothUnion { k: 0.044 },
                0.013,
            )),
            material: Some(fur_mat([253, 253, 251])),
            ..Default::default()
        },
    );

    // ─────────────────────────── 2. Articulated Hind Legs + Dark Toe Tips ───────────────────────────
    for (pivot_name, csg_name, claw_prefix, sx) in [
        ("StoatLegLPivot", "StoatLegLCsg", "StoatHindClawL", 0.084f32),
        ("StoatLegRPivot", "StoatLegRCsg", "StoatHindClawR", -0.084f32),
    ] {
        let leg_pivot = spawn_sample(
            world,
            SampleBlueprint {
                name: pivot_name.into(),
                parent: Some(hip_pivot),
                transform: Transform {
                    pos: [sx, -0.02, 0.010],
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let leg_csg = spawn_sample(
            world,
            SampleBlueprint {
                name: csg_name.into(),
                parent: Some(leg_pivot),
                csg_group: Some(CsgGroupComp {
                    resolution: Some(0.010),
                }),
                ..Default::default()
            },
        );
        spawn_sample(
            world,
            SampleBlueprint {
                name: format!("{csg_name}_Thigh"),
                parent: Some(leg_csg),
                transform: Transform {
                    pos: [0.0, -0.055, -0.005],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Ellipsoid {
                        radii: [0.056, 0.080, 0.064],
                    },
                    CsgOp::Union,
                    0.010,
                )),
                material: Some(fur_mat([249, 251, 255])),
                ..Default::default()
            },
        );
        spawn_sample(
            world,
            SampleBlueprint {
                name: format!("{csg_name}_Shin"),
                parent: Some(leg_csg),
                transform: Transform {
                    pos: [0.0, -0.125, 0.006],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Capsule {
                        radius: 0.034,
                        half_height: 0.055,
                    },
                    CsgOp::SmoothUnion { k: 0.024 },
                    0.010,
                )),
                material: Some(fur_mat([250, 252, 255])),
                ..Default::default()
            },
        );
        spawn_sample(
            world,
            SampleBlueprint {
                name: format!("{csg_name}_Foot"),
                parent: Some(leg_csg),
                transform: Transform {
                    pos: [0.0, -0.175, 0.036],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Ellipsoid {
                        radii: [0.040, 0.026, 0.068],
                    },
                    CsgOp::SmoothUnion { k: 0.020 },
                    0.010,
                )),
                material: Some(fur_mat([252, 254, 255])),
                ..Default::default()
            },
        );
        spawn_claw_tips(world, leg_pivot, claw_prefix, -0.180, 0.096, 0.018);
    }

    // ─────────────────────────── 3. Iconic Ermine Tail (Pure White + Jet-Black Tip) ───────────────────────────
    let tail_base = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatTailBasePivot".into(),
            parent: Some(hip_pivot),
            transform: Transform {
                pos: [0.0, 0.035, -0.108],
                rot_deg: [10.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatTailWhite".into(),
            parent: Some(tail_base),
            sdf: Some(sdf_part(
                SdfShape::SplineTube {
                    points: vec![
                        [0.0, 0.0, 0.0],
                        [0.0, 0.016, -0.105],
                        [0.0, 0.056, -0.210],
                        [0.0, 0.115, -0.300],
                    ],
                    radii: vec![0.048, 0.045, 0.040, 0.035],
                    closed: false,
                },
                0.011,
            )),
            material: Some(fur_mat([249, 251, 255])),
            ..Default::default()
        },
    );
    let tail_tip = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatTailTipPivot".into(),
            parent: Some(tail_base),
            transform: Transform {
                pos: [0.0, 0.115, -0.300],
                rot_deg: [6.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatTailBlackTip".into(),
            parent: Some(tail_tip),
            sdf: Some(sdf_part(
                SdfShape::SplineTube {
                    points: vec![
                        [0.0, 0.0, 0.0],
                        [0.0, 0.035, -0.065],
                        [0.0, 0.075, -0.125],
                        [0.0, 0.105, -0.168],
                    ],
                    radii: vec![0.034, 0.032, 0.024, 0.011],
                    closed: false,
                },
                0.009,
            )),
            material: Some(PixelMaterialComp {
                color: [16, 18, 24],
                palette_mode: MaterialPaletteMode::TrueColor,
                footprint: FootprintShape::SoftGaussian,
                roughness: 0.50,
                outline_group_id: 14,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // ─────────────────────────── 4. Supple Elongated Waist & Chest Spine Segments ───────────────────────────
    let waist_pivot = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatWaistPivot".into(),
            parent: Some(hip_pivot),
            transform: Transform {
                pos: [0.0, 0.21, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    let mid_torso_csg = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatMidTorsoCsg".into(),
            parent: Some(waist_pivot),
            csg_group: Some(CsgGroupComp {
                resolution: Some(0.013),
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatMidSpine".into(),
            parent: Some(mid_torso_csg),
            transform: Transform {
                pos: [0.0, 0.100, 0.0],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::SplineTube {
                    points: vec![
                        [0.0, -0.085, 0.0],
                        [0.0, 0.040, 0.002],
                        [0.0, 0.170, 0.004],
                        [0.0, 0.265, 0.006],
                    ],
                    radii: vec![0.115, 0.111, 0.108, 0.104],
                    closed: false,
                },
                CsgOp::Union,
                0.013,
            )),
            material: Some(fur_mat([250, 252, 255])),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatMidBelly".into(),
            parent: Some(mid_torso_csg),
            transform: Transform {
                pos: [0.0, 0.095, 0.042],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::Ellipsoid {
                    radii: [0.096, 0.160, 0.078],
                },
                CsgOp::SmoothUnion { k: 0.042 },
                0.013,
            )),
            material: Some(fur_mat([253, 253, 251])),
            ..Default::default()
        },
    );

    let chest_pivot = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatChestPivot".into(),
            parent: Some(waist_pivot),
            transform: Transform {
                pos: [0.0, 0.21, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    let chest_csg = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatChestCsg".into(),
            parent: Some(chest_pivot),
            csg_group: Some(CsgGroupComp {
                resolution: Some(0.012),
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatUpperTorso".into(),
            parent: Some(chest_csg),
            transform: Transform {
                pos: [0.0, 0.090, 0.005],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::Capsule {
                    radius: 0.104,
                    half_height: 0.110,
                },
                CsgOp::Union,
                0.012,
            )),
            material: Some(fur_mat([251, 253, 255])),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatChestFront".into(),
            parent: Some(chest_csg),
            transform: Transform {
                pos: [0.0, 0.088, 0.046],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::Ellipsoid {
                    radii: [0.094, 0.114, 0.082],
                },
                CsgOp::SmoothUnion { k: 0.035 },
                0.012,
            )),
            material: Some(fur_mat([254, 253, 250])),
            ..Default::default()
        },
    );
    for (name, sx) in [("StoatShoulderCapL", 0.068f32), ("StoatShoulderCapR", -0.068f32)] {
        spawn_sample(
            world,
            SampleBlueprint {
                name: name.into(),
                parent: Some(chest_csg),
                transform: Transform {
                    pos: [sx, 0.105, 0.020],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Ellipsoid {
                        radii: [0.056, 0.064, 0.058],
                    },
                    CsgOp::SmoothUnion { k: 0.030 },
                    0.012,
                )),
                material: Some(fur_mat([251, 253, 255])),
                ..Default::default()
            },
        );
    }

    // ─────────────────────────── 5. Articulated Forearms, Nimble Paws & Artist Paintbrush ───────────────────────────
    let mut right_shoulder_id = EntityId(0);
    for (is_right, pivot_name, csg_name, claw_prefix, sx, def_rot) in [
        (
            false,
            "StoatShoulderLPivot",
            "StoatArmLCsg",
            "StoatPawClawL",
            0.094f32,
            [-46.0, -10.0, 10.0],
        ),
        (
            true,
            "StoatShoulderRPivot",
            "StoatArmRCsg",
            "StoatPawClawR",
            -0.094f32,
            [-40.0, -16.0, -14.0],
        ),
    ] {
        let sh_pivot = spawn_sample(
            world,
            SampleBlueprint {
                name: pivot_name.into(),
                parent: Some(chest_pivot),
                transform: Transform {
                    pos: [sx, 0.110, 0.058],
                    rot_deg: def_rot,
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        if is_right {
            right_shoulder_id = sh_pivot;
        }
        let arm_csg = spawn_sample(
            world,
            SampleBlueprint {
                name: csg_name.into(),
                parent: Some(sh_pivot),
                csg_group: Some(CsgGroupComp {
                    resolution: Some(0.009),
                }),
                ..Default::default()
            },
        );
        spawn_sample(
            world,
            SampleBlueprint {
                name: format!("{csg_name}_Upper"),
                parent: Some(arm_csg),
                transform: Transform {
                    pos: [0.0, -0.058, 0.0],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Capsule {
                        radius: 0.036,
                        half_height: 0.058,
                    },
                    CsgOp::Union,
                    0.009,
                )),
                material: Some(fur_mat([251, 253, 255])),
                ..Default::default()
            },
        );
        spawn_sample(
            world,
            SampleBlueprint {
                name: format!("{csg_name}_Forearm"),
                parent: Some(arm_csg),
                transform: Transform {
                    pos: [0.0, -0.132, 0.012],
                    rot_deg: [-14.0, 0.0, 0.0],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Capsule {
                        radius: 0.030,
                        half_height: 0.055,
                    },
                    CsgOp::SmoothUnion { k: 0.022 },
                    0.009,
                )),
                material: Some(fur_mat([252, 254, 255])),
                ..Default::default()
            },
        );
        spawn_sample(
            world,
            SampleBlueprint {
                name: format!("{csg_name}_Paw"),
                parent: Some(arm_csg),
                transform: Transform {
                    pos: [0.0, -0.192, 0.034],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Ellipsoid {
                        radii: [0.035, 0.022, 0.044],
                    },
                    CsgOp::SmoothUnion { k: 0.016 },
                    0.009,
                )),
                material: Some(fur_mat([253, 254, 255])),
                ..Default::default()
            },
        );
        spawn_claw_tips(world, sh_pivot, claw_prefix, -0.194, 0.077, 0.017);
    }

    // Finely carved miniature walnut/brass artist paintbrush held gracefully outward to her right!
    let brush_grip = spawn_sample(
        world,
        SampleBlueprint {
            name: "PaintbrushGripPivot".into(),
            parent: Some(right_shoulder_id),
            transform: Transform {
                pos: [-0.018, -0.192, 0.044],
                rot_deg: [42.0, 18.0, 36.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "PaintbrushHandle".into(),
            parent: Some(brush_grip),
            sdf: Some(sdf_part(
                SdfShape::SplineTube {
                    points: vec![
                        [0.0, -0.11, 0.0],
                        [0.0, 0.0, 0.0],
                        [0.0, 0.14, 0.0],
                        [0.0, 0.30, 0.0],
                    ],
                    radii: vec![0.010, 0.015, 0.019, 0.017],
                    closed: false,
                },
                0.007,
            )),
            material: Some(PixelMaterialComp {
                color: [168, 100, 56],
                palette_mode: MaterialPaletteMode::TrueColor,
                footprint: FootprintShape::HardDisc,
                roughness: 0.44,
                outline_group_id: 15,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "PaintbrushFerrule".into(),
            parent: Some(brush_grip),
            transform: Transform {
                pos: [0.0, 0.325, 0.0],
                ..Default::default()
            },
            sdf: Some(sdf_part(
                SdfShape::Cylinder {
                    radius: 0.019,
                    half_height: 0.028,
                },
                0.006,
            )),
            material: Some(PixelMaterialComp {
                color: [234, 198, 108],
                palette_mode: MaterialPaletteMode::TrueColor,
                footprint: FootprintShape::HardDisc,
                roughness: 0.20,
                metallic: 0.88,
                outline_group_id: 15,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    let brush_tip = spawn_sample(
        world,
        SampleBlueprint {
            name: "PaintbrushTip".into(),
            parent: Some(brush_grip),
            transform: Transform {
                pos: [0.0, 0.415, 0.0],
                ..Default::default()
            },
            sdf: Some(sdf_part(
                SdfShape::RoundedCone {
                    r1: 0.026,
                    r2: 0.006,
                    height: 0.125,
                },
                0.006,
            )),
            material: Some(PixelMaterialComp {
                color: [255, 118, 168],
                palette_mode: MaterialPaletteMode::TrueColor,
                footprint: FootprintShape::SoftGaussian,
                roughness: 0.28,
                emissive_color: [1.0, 0.42, 0.66],
                emissive_intensity: 0.95,
                outline_group_id: 16,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "PaintbrushTrail".into(),
            parent: Some(brush_tip),
            transform: Transform {
                pos: [0.0, 0.055, 0.0],
                ..Default::default()
            },
            ribbon_trail: Some(RibbonTrailComp {
                enabled: true,
                emitting: false,
                lifetime_sec: 0.42,
                min_vertex_dist: 0.05,
                base_offset_local: [0.0, -0.04, 0.0],
                tip_offset_local: [0.0, 0.06, 0.0],
                thickness: 0.045,
                emissive_intensity: 1.5,
                outline_group_id: 16,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // ─────────────────────────── 6. Supple Winter-Ermine Neck & Reference-Faithful Wedge Head ───────────────────────────
    let neck_pivot = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatNeckPivot".into(),
            parent: Some(chest_pivot),
            transform: Transform {
                pos: [0.0, 0.195, 0.012],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    let neck_csg = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatNeckCsg".into(),
            parent: Some(neck_pivot),
            csg_group: Some(CsgGroupComp {
                resolution: Some(0.011),
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatNeckColumn".into(),
            parent: Some(neck_csg),
            sdf: Some(csg_child(
                SdfShape::SplineTube {
                    points: vec![
                        [0.0, -0.035, -0.004],
                        [0.0, 0.065, 0.010],
                        [0.0, 0.155, 0.022],
                    ],
                    radii: vec![0.098, 0.090, 0.084],
                    closed: false,
                },
                CsgOp::Union,
                0.011,
            )),
            material: Some(fur_mat([251, 253, 255])),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatNeckNape".into(),
            parent: Some(neck_csg),
            transform: Transform {
                pos: [0.0, 0.065, -0.025],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::Ellipsoid {
                    radii: [0.082, 0.085, 0.072],
                },
                CsgOp::SmoothUnion { k: 0.034 },
                0.011,
            )),
            material: Some(fur_mat([250, 252, 255])),
            ..Default::default()
        },
    );

    let head_pivot = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatHeadPivot".into(),
            parent: Some(neck_pivot),
            transform: Transform {
                pos: [0.0, 0.155, 0.024],
                ..Default::default()
            },
            ..Default::default()
        },
    );

    // Seamless velvety white mustelid skull + sleek sloping forehead wedge + dainty tapered snout + cupped ears!
    let head_fur_csg = spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatHeadFurCsg".into(),
            parent: Some(head_pivot),
            csg_group: Some(CsgGroupComp {
                resolution: Some(0.0085),
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatCranium".into(),
            parent: Some(head_fur_csg),
            transform: Transform {
                pos: [0.0, 0.068, 0.006],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::Ellipsoid {
                    radii: [0.095, 0.076, 0.100],
                },
                CsgOp::Union,
                0.0085,
            )),
            material: Some(fur_mat([252, 254, 255])),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatOcciput".into(),
            parent: Some(head_fur_csg),
            transform: Transform {
                pos: [0.0, 0.036, -0.022],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::Ellipsoid {
                    radii: [0.088, 0.082, 0.086],
                },
                CsgOp::SmoothUnion { k: 0.038 },
                0.0085,
            )),
            material: Some(fur_mat([251, 253, 255])),
            ..Default::default()
        },
    );
    // Smooth throat-to-jaw blend so profile flows seamlessly from neck into chin (frame_017!)
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatThroatBlend".into(),
            parent: Some(head_fur_csg),
            transform: Transform {
                pos: [0.0, -0.010, 0.026],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::Ellipsoid {
                    radii: [0.080, 0.056, 0.076],
                },
                CsgOp::SmoothUnion { k: 0.036 },
                0.0085,
            )),
            material: Some(fur_mat([252, 254, 255])),
            ..Default::default()
        },
    );
    // Sleek straight-sloping wedge nose bridge (authentic frame_017 & frame_022 profile!)
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatForeheadBridge".into(),
            parent: Some(head_fur_csg),
            transform: Transform {
                pos: [0.0, 0.058, 0.092],
                rot_deg: [104.0, 0.0, 0.0],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::RoundedCone {
                    r1: 0.068,
                    r2: 0.026,
                    height: 0.135,
                },
                CsgOp::SmoothUnion { k: 0.032 },
                0.0085,
            )),
            material: Some(fur_mat([253, 254, 255])),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatSnout".into(),
            parent: Some(head_fur_csg),
            transform: Transform {
                pos: [0.0, 0.042, 0.114],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::Ellipsoid {
                    radii: [0.050, 0.036, 0.068],
                },
                CsgOp::SmoothUnion { k: 0.026 },
                0.0085,
            )),
            material: Some(fur_mat([254, 255, 255])),
            ..Default::default()
        },
    );
    for (cheek_name, pad_name, sx) in [
        ("StoatCheekL", "StoatWhiskerPadL", 1.0f32),
        ("StoatCheekR", "StoatWhiskerPadR", -1.0f32),
    ] {
        spawn_sample(
            world,
            SampleBlueprint {
                name: cheek_name.into(),
                parent: Some(head_fur_csg),
                transform: Transform {
                    pos: [sx * 0.062, 0.040, 0.044],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Ellipsoid {
                        radii: [0.058, 0.048, 0.062],
                    },
                    CsgOp::SmoothUnion { k: 0.030 },
                    0.0085,
                )),
                material: Some(fur_mat([252, 254, 255])),
                ..Default::default()
            },
        );
        spawn_sample(
            world,
            SampleBlueprint {
                name: pad_name.into(),
                parent: Some(head_fur_csg),
                transform: Transform {
                    pos: [sx * 0.026, 0.032, 0.132],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Ellipsoid {
                        radii: [0.027, 0.020, 0.028],
                    },
                    CsgOp::SmoothUnion { k: 0.018 },
                    0.0085,
                )),
                material: Some(fur_mat([255, 255, 255])),
                ..Default::default()
            },
        );
    }
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatChin".into(),
            parent: Some(head_fur_csg),
            transform: Transform {
                pos: [0.0, 0.018, 0.098],
                ..Default::default()
            },
            sdf: Some(csg_child(
                SdfShape::Ellipsoid {
                    radii: [0.038, 0.024, 0.050],
                },
                CsgOp::SmoothUnion { k: 0.022 },
                0.0085,
            )),
            material: Some(fur_mat([253, 254, 255])),
            ..Default::default()
        },
    );
    // Short rounded semicircular white ears (real ermine silhouette) with gentle SmoothSubtract front ear cup!
    for (outer_name, hollow_name, sx) in [
        ("StoatEarOuterL", "StoatEarHollowL", 1.0f32),
        ("StoatEarOuterR", "StoatEarHollowR", -1.0f32),
    ] {
        spawn_sample(
            world,
            SampleBlueprint {
                name: outer_name.into(),
                parent: Some(head_fur_csg),
                transform: Transform {
                    pos: [sx * 0.082, 0.124, -0.018],
                    rot_deg: [10.0, sx * 22.0, -sx * 22.0],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Ellipsoid {
                        radii: [0.044, 0.048, 0.022],
                    },
                    CsgOp::SmoothUnion { k: 0.018 },
                    0.0085,
                )),
                material: Some(fur_mat([252, 254, 255])),
                ..Default::default()
            },
        );
        spawn_sample(
            world,
            SampleBlueprint {
                name: hollow_name.into(),
                parent: Some(head_fur_csg),
                transform: Transform {
                    pos: [sx * 0.081, 0.123, -0.003],
                    rot_deg: [10.0, sx * 22.0, -sx * 22.0],
                    ..Default::default()
                },
                sdf: Some(csg_child(
                    SdfShape::Ellipsoid {
                        radii: [0.025, 0.028, 0.014],
                    },
                    CsgOp::SmoothSubtract { k: 0.010 },
                    0.0085,
                )),
                material: Some(fur_mat([252, 254, 255])),
                ..Default::default()
            },
        );
    }

    // Standalone ultra-crisp facial features (5–7 mm resolution — never blurred into white fur!)
    for (inner_name, eye_name, rim_name, shine_name, sx) in [
        ("StoatEarInnerL", "StoatEyeL", "StoatEyeRimL", "StoatEyeShineL", 1.0f32),
        ("StoatEarInnerR", "StoatEyeR", "StoatEyeRimR", "StoatEyeShineR", -1.0f32),
    ] {
        // Luminous soft pale-blush inner ear lining tucked cleanly into the ear cup
        spawn_sample(
            world,
            SampleBlueprint {
                name: inner_name.into(),
                parent: Some(head_pivot),
                transform: Transform {
                    pos: [sx * 0.080, 0.123, -0.010],
                    rot_deg: [10.0, sx * 22.0, -sx * 22.0],
                    ..Default::default()
                },
                sdf: Some(sdf_part(
                    SdfShape::Ellipsoid {
                        radii: [0.024, 0.028, 0.010],
                    },
                    0.007,
                )),
                material: Some(PixelMaterialComp {
                    color: [252, 212, 220],
                    palette_mode: MaterialPaletteMode::TrueColor,
                    footprint: FootprintShape::SoftGaussian,
                    roughness: 0.58,
                    emissive_color: [1.0, 0.82, 0.86],
                    emissive_intensity: 0.10,
                    subsurface_color: [255, 195, 206],
                    subsurface_opacity: 0.45,
                    outline_group_id: 10,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        // Subtle dark eyelid rim for depth
        spawn_sample(
            world,
            SampleBlueprint {
                name: rim_name.into(),
                parent: Some(head_pivot),
                transform: Transform {
                    pos: [sx * 0.056, 0.072, 0.090],
                    ..Default::default()
                },
                sdf: Some(sdf_part(
                    SdfShape::Ellipsoid {
                        radii: [0.027, 0.025, 0.022],
                    },
                    0.006,
                )),
                material: Some(PixelMaterialComp {
                    color: [28, 22, 30],
                    palette_mode: MaterialPaletteMode::TrueColor,
                    footprint: FootprintShape::SoftGaussian,
                    roughness: 0.45,
                    outline_group_id: 12,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        // Glossy pure obsidian-black bead eye (authentic ermine dark bean eyes from frame_010 & frame_017!)
        spawn_sample(
            world,
            SampleBlueprint {
                name: eye_name.into(),
                parent: Some(head_pivot),
                transform: Transform {
                    pos: [sx * 0.058, 0.072, 0.095],
                    ..Default::default()
                },
                sdf: Some(sdf_part(
                    SdfShape::Ellipsoid {
                        radii: [0.025, 0.024, 0.025],
                    },
                    0.0055,
                )),
                material: Some(PixelMaterialComp {
                    color: [6, 6, 10],
                    palette_mode: MaterialPaletteMode::TrueColor,
                    footprint: FootprintShape::HardDisc,
                    roughness: 0.02,
                    clear_coat: 1.0,
                    clear_coat_roughness: 0.015,
                    outline_group_id: 12,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        // Tiny pinpoint natural diamond sky catchlight (subtle upper corner — keeps 92% pure glossy black!)
        spawn_sample(
            world,
            SampleBlueprint {
                name: shine_name.into(),
                parent: Some(head_pivot),
                transform: Transform {
                    pos: [sx * 0.067, 0.082, 0.116],
                    ..Default::default()
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::Sphere { radius: 0.0032 },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    res_override: Some(0.005),
                    splat_scale: 0.56,
                    anisotropy: 0.05,
                    jitter: 0.02,
                }),
                material: Some(PixelMaterialComp {
                    color: [255, 255, 255],
                    palette_mode: MaterialPaletteMode::TrueColor,
                    footprint: FootprintShape::HardDisc,
                    emissive_color: [0.95, 0.98, 1.0],
                    emissive_intensity: 1.4,
                    outline_group_id: 12,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
    }

    // Dainty glossy dark berry-black triangular button nose protruding crisply at the muzzle tip!
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatNose".into(),
            parent: Some(head_pivot),
            transform: Transform {
                pos: [0.0, 0.043, 0.190],
                ..Default::default()
            },
            sdf: Some(sdf_part(
                SdfShape::Ellipsoid {
                    radii: [0.019, 0.014, 0.016],
                },
                0.0055,
            )),
            material: Some(PixelMaterialComp {
                color: [48, 14, 24],
                palette_mode: MaterialPaletteMode::TrueColor,
                footprint: FootprintShape::HardDisc,
                roughness: 0.14,
                clear_coat: 0.78,
                clear_coat_roughness: 0.08,
                outline_group_id: 12,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        world,
        SampleBlueprint {
            name: "StoatMouthLine".into(),
            parent: Some(head_pivot),
            transform: Transform {
                pos: [0.0, 0.027, 0.160],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Ellipsoid {
                    radii: [0.010, 0.004, 0.006],
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.005),
                splat_scale: 0.75,
                anisotropy: 0.10,
                jitter: 0.03,
            }),
            material: Some(PixelMaterialComp {
                color: [64, 42, 50],
                palette_mode: MaterialPaletteMode::TrueColor,
                footprint: FootprintShape::SoftGaussian,
                roughness: 0.55,
                outline_group_id: 12,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    stoat_root
}

/// Curated bright, crisp winter-storybook RenderSettings for `snow_stoat_painter`.
pub fn snow_stoat_render_settings() -> RenderSettings {
    let mut rs = RenderSettings::default();
    rs.pipeline_mode = StylizationPipelineMode::None;
    rs.pixel_scale = 1;
    rs.splat_scale = 1.05;
    rs.background_srgb = [0.68, 0.84, 0.98];
    rs.sun_azimuth_deg = 36.0;
    rs.sun_elevation_deg = 44.0;
    rs.sun_color_srgb = [1.0, 0.96, 0.90];
    rs.sun_intensity = 1.45;
    rs.ambient_strength = 0.48;
    rs.lighting.shadows_enabled = true;
    rs.lighting.sky_intensity = 1.15;
    rs.color.tonemapper = TonemapperKind::AgX;
    rs.post.bloom_enabled = true;
    rs.post.bloom_intensity = 0.22;
    rs.post.bloom_threshold = 0.94;
    rs.post.exposure_ev100 = 0.05;
    rs
}

/// Curated Scene Editor orbit camera framing the little white stoat & sunlit alpine snowfield.
pub fn snow_stoat_editor_camera() -> OrbitCamera {
    OrbitCamera {
        target: Vec3::new(0.0, 0.85, 0.0),
        yaw: 0.42,
        pitch: 0.36,
        roll_rad: 0.0,
        distance: 7.4,
        fov_y_deg: 44.0,
        ortho_half_height: 5.5,
        near: 0.1,
        far: 180.0,
        projection: ProjectionMode::Perspective,
        pixel_snap: false,
        auto_turntable: false,
        turntable_speed: 0.4,
    }
}

/// Build the complete playable **Snow-Spirit Little White Stoat Painter** alpine snowfield scene.
pub fn preset_snow_stoat_painter() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "Snow-Spirit White Stoat Painter (3rd-Person)".to_string(),
        default_res: 0.09,
        default_palette: None,
        background: [0.68, 0.84, 0.98],
    });

    // 1. Wide Sunlit *A Short Hike* Alpine Snowfield Ground (48m x 48m, top surface strictly at y = 0.0)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SnowfieldGround".into(),
            tags: vec!["static".into(), "floor".into(), "snow".into()],
            transform: Transform {
                pos: [0.0, -0.45, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [24.0, 0.45, 24.0],
                    radius: 0.06,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.32),
                splat_scale: 1.18,
                anisotropy: 0.20,
                jitter: 0.14,
            }),
            material: Some(PixelMaterialComp {
                color: [236, 244, 255],
                palette_mode: MaterialPaletteMode::TrueColor,
                footprint: FootprintShape::SoftGaussian,
                roughness: 0.76,
                color_noise: 0.04,
                subsurface_color: [195, 226, 255],
                subsurface_opacity: 0.30,
                outline_group_id: 1,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 2. Playable Jumping Snow Terraces & Rolling Drifts (placed along the east ridge for open foreground framing!)
    for (name, pos, half_ext, col) in [
        ("SnowStepPad1", [4.8, 0.22, 2.4], [1.15, 0.22, 1.15], [228, 241, 255]),
        ("SnowStepPad2", [6.8, 0.62, 1.0], [1.20, 0.24, 1.20], [210, 234, 255]),
        ("SnowStepPad3", [6.4, 1.12, -1.2], [1.30, 0.26, 1.30], [196, 228, 255]),
        ("SnowVistaRidge", [7.6, 1.65, -4.4], [2.40, 0.38, 2.00], [234, 245, 255]),
        ("SnowDriftWest", [-9.2, 0.42, -3.4], [3.20, 0.50, 2.60], [238, 246, 255]),
        ("SnowDriftNorth", [-1.2, 0.55, 11.4], [5.20, 0.65, 2.80], [238, 246, 255]),
    ] {
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: name.into(),
                tags: vec!["static".into(), "snow".into()],
                transform: Transform {
                    pos,
                    ..Default::default()
                },
                sdf: Some(ProceduralSdfComp {
                    shape: SdfShape::RoundBox {
                        half_extents: half_ext,
                        radius: 0.14,
                    },
                    op: CsgOp::Union,
                    modifiers: Vec::new(),
                    res_override: Some(0.16),
                    splat_scale: 1.12,
                    anisotropy: 0.18,
                    jitter: 0.12,
                }),
                material: Some(snow_mat(col, 0.66, 2)),
                ..Default::default()
            },
        );
    }

    // 3. Wooden Painting Easel + Blank Snow Canvas Board (walk up and paint directly onto it!)
    let easel_root = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SnowCanvasEasel".into(),
            tags: vec!["prop".into(), "easel".into()],
            transform: Transform {
                pos: [0.0, 0.0, 4.6],
                rot_deg: [0.0, 180.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "EaselBoard".into(),
            parent: Some(easel_root),
            tags: vec!["static".into(), "paintable".into()],
            transform: Transform {
                pos: [0.0, 1.15, 0.0],
                rot_deg: [-8.0, 0.0, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [1.15, 0.78, 0.07],
                    radius: 0.03,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.09),
                splat_scale: 1.05,
                anisotropy: 0.15,
                jitter: 0.08,
            }),
            material: Some(PixelMaterialComp {
                color: [252, 248, 240],
                palette_mode: MaterialPaletteMode::TrueColor,
                footprint: FootprintShape::Square,
                roughness: 0.82,
                outline_group_id: 20,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    for (leg_name, pos, rot) in [
        ("EaselLegL", [-0.72, 0.65, -0.09], [8.0, 0.0, -8.0]),
        ("EaselLegR", [0.72, 0.65, -0.09], [8.0, 0.0, 8.0]),
        ("EaselLegBack", [0.0, 0.65, -0.46], [-24.0, 0.0, 0.0]),
    ] {
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: leg_name.into(),
                parent: Some(easel_root),
                transform: Transform {
                    pos,
                    rot_deg: rot,
                    ..Default::default()
                },
                sdf: Some(sdf_part(
                    SdfShape::Capsule {
                        radius: 0.048,
                        half_height: 0.68,
                    },
                    0.06,
                )),
                material: Some(PixelMaterialComp {
                    color: [148, 96, 58],
                    palette_mode: MaterialPaletteMode::TrueColor,
                    footprint: FootprintShape::HardDisc,
                    roughness: 0.72,
                    outline_group_id: 21,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
    }

    // 4. Cheerful Companion Snowman on the Left Side of the Meadow
    let snowman = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "CompanionSnowman".into(),
            tags: vec!["prop".into(), "snowman".into()],
            transform: Transform {
                pos: [-3.8, 0.0, 2.8],
                rot_deg: [0.0, 145.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SnowmanBase".into(),
            parent: Some(snowman),
            transform: Transform {
                pos: [0.0, 0.42, 0.0],
                ..Default::default()
            },
            sdf: Some(sdf_part(SdfShape::Sphere { radius: 0.46 }, 0.075)),
            material: Some(snow_mat([246, 250, 255], 0.78, 22)),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SnowmanHead".into(),
            parent: Some(snowman),
            transform: Transform {
                pos: [0.0, 1.04, 0.0],
                ..Default::default()
            },
            sdf: Some(sdf_part(SdfShape::Sphere { radius: 0.30 }, 0.065)),
            material: Some(snow_mat([248, 252, 255], 0.75, 22)),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SnowmanScarf".into(),
            parent: Some(snowman),
            transform: Transform {
                pos: [0.0, 0.80, 0.0],
                ..Default::default()
            },
            sdf: Some(sdf_part(
                SdfShape::Torus {
                    major_radius: 0.28,
                    minor_radius: 0.068,
                },
                0.055,
            )),
            material: Some(PixelMaterialComp {
                color: [232, 74, 92],
                palette_mode: MaterialPaletteMode::TrueColor,
                footprint: FootprintShape::SoftGaussian,
                roughness: 0.72,
                outline_group_id: 23,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SnowmanCarrotNose".into(),
            parent: Some(snowman),
            transform: Transform {
                pos: [0.0, 1.03, 0.34],
                rot_deg: [90.0, 0.0, 0.0],
                ..Default::default()
            },
            sdf: Some(sdf_part(
                SdfShape::RoundedCone {
                    r1: 0.052,
                    r2: 0.012,
                    height: 0.24,
                },
                0.04,
            )),
            material: Some(PixelMaterialComp {
                color: [255, 134, 42],
                palette_mode: MaterialPaletteMode::TrueColor,
                footprint: FootprintShape::HardDisc,
                roughness: 0.55,
                outline_group_id: 24,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 5. Frosted Winter Pines + Alpine Boulders Framing the Wide Clearing (pushed out for airy A Short Hike sightlines!)
    for (idx, (pos, height, seed)) in [
        ([-9.6, 0.0, 8.4], 5.2, 101u32),
        ([10.2, 0.0, 7.6], 5.6, 202u32),
        ([-10.8, 0.0, -7.2], 5.8, 303u32),
        ([10.4, 0.0, -8.4], 5.4, 404u32),
        ([-2.8, 0.0, 11.2], 4.8, 505u32),
        ([4.2, 0.0, 11.8], 5.0, 606u32),
    ]
    .iter()
    .enumerate()
    {
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: format!("WinterPine_{}", idx + 1),
                tags: vec!["static".into(), "foliage".into()],
                transform: Transform {
                    pos: *pos,
                    ..Default::default()
                },
                vegetation: Some(VegetationComp {
                    kind: VegetationKind::Tree,
                    canopy_style: CanopyStyle::ConiferTiers,
                    height: *height,
                    canopy_radius: 1.65,
                    seed: *seed,
                    bark_color: [104, 76, 56],
                    leaf_color: [72, 128, 118],
                    leaf_tip_color: [232, 245, 255],
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
    }
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SnowBoulderNorthWest".into(),
            tags: vec!["static".into(), "rock".into()],
            transform: Transform {
                pos: [-7.4, 0.0, -7.8],
                ..Default::default()
            },
            geo_form: Some(GeoFormComp {
                kind: GeoFormKind::LayeredRock,
                size: [3.0, 1.9, 2.8],
                snow_cap: 0.78,
                primary_color: [132, 146, 168],
                secondary_color: [164, 180, 202],
                seed: 77,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 6. Cozy Warm Winter Trail Lanterns casting golden warmth across the snow
    for (idx, pos) in [([-4.6, 0.0, -3.6]), ([5.2, 0.0, 4.2])].iter().enumerate() {
        let post = spawn_sample(
            &mut world,
            SampleBlueprint {
                name: format!("SnowLantern_{}", idx + 1),
                tags: vec!["prop".into(), "light".into()],
                transform: Transform {
                    pos: *pos,
                    ..Default::default()
                },
                sdf: Some(sdf_part(
                    SdfShape::Cylinder {
                        radius: 0.06,
                        half_height: 0.85,
                    },
                    0.06,
                )),
                material: Some(PixelMaterialComp {
                    color: [112, 76, 52],
                    palette_mode: MaterialPaletteMode::TrueColor,
                    roughness: 0.78,
                    outline_group_id: 26,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
        spawn_sample(
            &mut world,
            SampleBlueprint {
                name: format!("SnowLanternGlow_{}", idx + 1),
                parent: Some(post),
                transform: Transform {
                    pos: [0.0, 0.96, 0.0],
                    ..Default::default()
                },
                sdf: Some(sdf_part(SdfShape::Sphere { radius: 0.16 }, 0.045)),
                material: Some(PixelMaterialComp {
                    color: [255, 224, 152],
                    palette_mode: MaterialPaletteMode::TrueColor,
                    emissive_color: [1.0, 0.78, 0.36],
                    emissive_intensity: 2.8,
                    outline_group_id: 27,
                    ..Default::default()
                }),
                point_light: Some(PointLightComp {
                    color: [1.0, 0.82, 0.50],
                    intensity: 4.8,
                    radius: 8.5,
                    cast_shadows: false,
                    ..Default::default()
                }),
                ..Default::default()
            },
        );
    }

    // 7. Zero-Copy Live GPU Paint Canvas (`DynamicSplatComp` — 6,000 vibrant paint splats!)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SnowPaintCanvas".into(),
            tags: vec!["paint_canvas".into()],
            dynamic_splat: Some(DynamicSplatComp {
                capacity: 6000,
                initial_uri: None,
                enabled: true,
            }),
            material: Some(PixelMaterialComp {
                color: [255, 255, 255],
                palette_mode: MaterialPaletteMode::TrueColor,
                footprint: FootprintShape::HardDisc,
                roughness: 0.34,
                metallic: 0.02,
                opacity: 0.98,
                tint_override: false,
                outline_group_id: 30,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 8. Reference-Faithful Snow-Spirit White Stoat Hero at Center Clearing!
    let stoat_id = spawn_snow_stoat_rig(&mut world, [0.0, 0.02, 0.0]);

    // 9. *A Short Hike* + Unity Cinemachine Third-Person Camera Module
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MainCameraBrain".into(),
            tags: vec!["camera".into()],
            camera_brain: Some(CameraBrainComp::default()),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "ThirdPersonCamera".into(),
            tags: vec!["camera".into(), "third_person".into()],
            transform: Transform {
                pos: [0.0, 4.6, -7.6],
                ..Default::default()
            },
            virtual_camera: Some(VirtualCameraComp {
                priority: 20,
                enabled: true,
                player_index: 0,
                lens: CameraLensDef {
                    projection: ProjectionMode::Perspective,
                    fov_y_deg: 43.0,
                    near: 0.1,
                    far: 180.0,
                    ..Default::default()
                },
                body: CameraBodyMode::third_person_short_hike(stoat_id.0),
                aim: CameraAimMode::SameAsTransform,
                spring_arm: Some(SpringArmConfig {
                    enabled: true,
                    probe_radius: 0.28,
                    min_dist: 2.2,
                    pull_in_speed: 14.0,
                    return_speed: 4.5,
                }),
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 10. Crisp Morning Winter Sun + Cool Alpine Sky Light
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "WinterMorningSun".into(),
            tags: vec!["light".into()],
            transform: Transform {
                pos: [8.0, 14.0, 8.0],
                rot_deg: [-44.0, 36.0, 0.0],
                ..Default::default()
            },
            directional_light: Some(DirectionalLightComp {
                color: [1.0, 0.96, 0.90],
                intensity: 1.45,
                cast_shadows: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "AlpineSkyLight".into(),
            tags: vec!["light".into()],
            sky_light: Some(SkyLightComp {
                zenith_color: [0.56, 0.78, 1.0],
                horizon_color: [0.84, 0.92, 1.0],
                ground_color: [0.78, 0.86, 0.96],
                intensity: 1.15,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 11. Sleek RunTime Painter HUD (`UiCanvasComp` — renders strictly inside the RunTime window!)
    let mut hud_root = UiNode::root_container();
    hud_root.children = vec![UiNode {
        id: "stoat_hud_panel".into(),
        visible: true,
        kind: UiNodeKind::Panel,
        anchor: UiAnchor::BottomLeft,
        pos: [14.0, -68.0],
        size: [620.0, 54.0],
        bg_color: [14, 20, 32, 198],
        border_color: [120, 210, 255, 180],
        border_width: 1.5,
        children: vec![
            UiNode {
                id: "stoat_color_swatch".into(),
                visible: true,
                kind: UiNodeKind::Panel,
                anchor: UiAnchor::TopLeft,
                pos: [10.0, 10.0],
                size: [34.0, 34.0],
                bg_color: [255, 118, 168, 255],
                border_color: [255, 255, 255, 230],
                border_width: 1.5,
                ..Default::default()
            },
            UiNode {
                id: "stoat_palette_lbl".into(),
                visible: true,
                kind: UiNodeKind::Label,
                anchor: UiAnchor::TopLeft,
                pos: [54.0, 8.0],
                size: [556.0, 18.0],
                text: "[UPRIGHT WALK] | 1: SAKURA PINK | SNOW | SIZE 0.16 | 0 SPLATS".into(),
                text_color: [242, 248, 255, 255],
                font_scale: 1.0,
                ..Default::default()
            },
            UiNode {
                id: "stoat_controls_lbl".into(),
                visible: true,
                kind: UiNodeKind::Label,
                anchor: UiAnchor::TopLeft,
                pos: [54.0, 28.0],
                size: [556.0, 18.0],
                text: "WASD Walk | Shift/Tab 4-Leg Run | Space Jump | LMB/J Paint | RMB Orbit | 1-6/C Color | Q/E Size | V Air | R Clear".into(),
                text_color: [176, 212, 240, 240],
                font_scale: 1.0,
                ..Default::default()
            },
        ],
        ..Default::default()
    }];
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "StoatPainterHud".into(),
            tags: vec!["ui".into(), "hud".into()],
            ui_canvas: Some(UiCanvasComp {
                enabled: true,
                layer_order: 5,
                pixel_scale: 1,
                render_target: None,
                render_target_size: [640, 360],
                root: hud_root,
            }),
            ..Default::default()
        },
    );

    world.rebuild_children_and_transforms();
    world
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::scene_doc::SceneDoc;
    use std::path::PathBuf;

    #[test]
    fn snow_stoat_preset_compiles_and_roundtrips() {
        let world = preset_snow_stoat_painter();
        let doc = SceneDoc::from_world_with_settings(
            &world,
            Some(snow_stoat_render_settings()),
            Some(snow_stoat_editor_camera()),
        );
        assert!(
            doc.entities.len() >= 55,
            "snow_stoat_painter should spawn the full fine-sculpted articulated stoat, meadow, easel, snowman & Cinemachine rig"
        );
        assert!(
            doc.entities.iter().any(|e| e.name == "SnowStoatHero"),
            "SnowStoatHero must exist"
        );
        assert!(
            doc.entities.iter().any(|e| e.name == "StoatHeadFurCsg"),
            "StoatHeadFurCsg smooth-CSG sculpted head must exist"
        );
        assert!(
            doc.entities.iter().any(|e| e.name == "ThirdPersonCamera"),
            "ThirdPersonCamera must exist"
        );
        assert!(
            doc.entities.iter().any(|e| e.name == "SnowPaintCanvas"),
            "SnowPaintCanvas must exist"
        );
        let round = doc.to_world();
        assert_eq!(
            round.entity_count(),
            world.entity_count(),
            "SceneDoc roundtrip must preserve all entities"
        );
    }

    #[test]
    #[ignore = "Generates scenes/snow_stoat_painter.ron on demand"]
    fn export_snow_stoat_scene() {
        let world = preset_snow_stoat_painter();
        let doc = SceneDoc::from_world_with_settings(
            &world,
            Some(snow_stoat_render_settings()),
            Some(snow_stoat_editor_camera()),
        );
        let out = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scenes")
            .join("snow_stoat_painter.ron");
        doc.save_ron(&out)
            .unwrap_or_else(|e| panic!("failed to save {}: {e}", out.display()));
    }
}
