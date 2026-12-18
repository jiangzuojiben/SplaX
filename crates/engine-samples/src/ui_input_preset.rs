use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_core::camera::ProjectionMode;
use engine_render_config::render_settings::{AnimMode, FootprintShape};
use engine_ecs::components::{
    CameraComp, DirectionalLightComp, PointLightComp, ProceduralAnimComp, ScriptComp, SkyLightComp,
    Transform,
};
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_gameplay::{CharacterControlMode, CharacterControllerComp};
use engine_input::{ContextBindingEntry, PlayerInputComp};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_ui::{UiAnchor, UiCanvasComp, UiNode, UiNodeKind};

/// Canonical Luau module name for `UI_SANDBOX_HUD_LUAU` (registered in `demo_scripts.rs`).
pub const UI_SANDBOX_HUD_MODULE: &str = "behaviors/ui_sandbox_hud";

/// Embedded demo Luau HUD controller for the `ui_input_sandbox` showcase preset.
/// - Handles `ctx.ui.was_clicked(...)` for HUD boost button (`hud_action_btn`),
///   high-Z modal confirm button (`modal_confirm_btn`), and occluded underlay button (`base_underlay_btn`).
/// - Updates HUD label (`hud_status_lbl`) and progress bar (`hud_energy_bar`) via `ctx.ui.set_text` / `ctx.ui.set_progress`.
/// - Gently orbits/bobs `FloatingBeacon` so the `WorldAnchor` (`beacon_tag`) tracks a moving 3D target.
pub const UI_SANDBOX_HUD_LUAU: &str = r#"
local M = {}

function M.on_ready(ctx, self)
    self.action_clicks = 0
    self.modal_clicks = 0
    self.underlay_clicks = 0
    self.primary_fire_count = 0
    self.energy = 0.25
    self.elapsed = 0.0
    self.beacon_id = ctx.world.find_by_name("FloatingBeacon")
    ctx.world.set_custom(ctx.owner, "action_clicks", 0)
    ctx.world.set_custom(ctx.owner, "modal_clicks", 0)
    ctx.world.set_custom(ctx.owner, "underlay_clicks", 0)
    ctx.world.set_custom(ctx.owner, "primary_fire_count", 0)
    ctx.log("UI_SANDBOX: HUD controller ready (beacon=" .. tostring(self.beacon_id) .. ")")
end

function M.on_action(ctx, self, ev)
    if ev.action == "primary_fire" and (ev.event == "Triggered" or ev.event == "Started") then
        self.primary_fire_count = (self.primary_fire_count or 0) + 1
        ctx.world.set_custom(ctx.owner, "primary_fire_count", self.primary_fire_count)
    end
end

function M.on_physics_tick(ctx, self, dt)
    self.elapsed = (self.elapsed or 0.0) + dt

    -- Drive FloatingBeacon along a smooth 3D orbit/bob so WorldAnchor projects dynamically across screen space.
    local beacon = self.beacon_id or ctx.world.find_by_name("FloatingBeacon")
    if beacon then
        self.beacon_id = beacon
        local t = self.elapsed
        local bx = math.sin(t * 2.2) * 1.45
        local by = 1.65 + math.cos(t * 3.1) * 0.32
        local bz = -1.6 + math.cos(t * 2.2) * 0.65
        ctx.world.set_pos(beacon, { bx, by, bz })
    end

    if ctx.ui.was_clicked("hud_action_btn") then
        self.action_clicks = (self.action_clicks or 0) + 1
        self.energy = math.min(1.0, (self.energy or 0.25) + 0.25)
        ctx.ui.set_text("hud_status_lbl", "ACTION CLICKS: " .. tostring(self.action_clicks))
        ctx.ui.set_progress("hud_energy_bar", self.energy)
        ctx.world.set_custom(ctx.owner, "action_clicks", self.action_clicks)
        ctx.world.set_custom(ctx.owner, "last_clicked", "hud_action_btn")
        ctx.log("UI_SANDBOX: hud_action_btn clicked (#" .. tostring(self.action_clicks) .. "), energy=" .. string.format("%.2f", self.energy))
    end

    if ctx.ui.was_clicked("modal_confirm_btn") then
        self.modal_clicks = (self.modal_clicks or 0) + 1
        ctx.ui.set_text("modal_status_lbl", "MODAL OK x" .. tostring(self.modal_clicks))
        ctx.world.set_custom(ctx.owner, "modal_clicks", self.modal_clicks)
        ctx.world.set_custom(ctx.owner, "last_clicked", "modal_confirm_btn")
        ctx.log("UI_SANDBOX: modal_confirm_btn clicked (#" .. tostring(self.modal_clicks) .. ")")
    end

    if ctx.ui.was_clicked("base_underlay_btn") then
        self.underlay_clicks = (self.underlay_clicks or 0) + 1
        ctx.world.set_custom(ctx.owner, "underlay_clicks", self.underlay_clicks)
        ctx.world.set_custom(ctx.owner, "last_clicked", "base_underlay_btn")
        ctx.log("UI_SANDBOX: base_underlay_btn clicked (#" .. tostring(self.underlay_clicks) .. ")")
    end
end

return M
"#;

/// Built-in Multi-Canvas Retained UI + 2-Player Enhanced Input Sandbox (`ui_input_sandbox`):
/// - Arena floor + 4 colorful 3D landmarks + crisp lighting + framed primary `CameraComp`
/// - `PlayerHeroP1` (`player_index: 0`, `block_when_ui_focused: true`, KCC + SDF visuals + `behaviors/ui_sandbox_hud`)
/// - `PlayerHeroP2` (`player_index: 1`, KCC + distinct magenta/gold SDF visuals for 2-player isolation)
/// - `FloatingBeacon` (moving 3D target with `ProceduralAnimComp` + Luau orbit) tracked by a `WorldAnchor` UI node
/// - `BaseHudCanvas` (`layer_order: 0`) with `Panel`, `Label`, `ProgressBar`, `Image`, `Button`, `WorldAnchor`,
///   and an overlapping `base_underlay_btn` occluded by `ModalOverlayCanvas` (`layer_order: 10`) `modal_confirm_btn`!
pub fn preset_ui_input_sandbox() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX UI & Enhanced Input Sandbox".to_string(),
        default_res: 0.11,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.06, 0.09, 0.16],
    });

    // 1. Arena Floor (top surface at y = 0.0, X in [-5.5, 5.5], Z in [-4.5, 4.5])
    spawn_sample(&mut world, SampleBlueprint {
        name: "SandboxArenaFloor".into(),
        tags: vec!["static".into(), "floor".into()],
        transform: Transform {
            pos: [0.0, -0.35, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [5.5, 0.35, 4.5],
                radius: 0.05,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.14),
            splat_scale: 0.92,
            anisotropy: 0.22,
            jitter: 0.14,
        }),
        material: Some(PixelMaterialComp {
            color: [78, 94, 124],
            ramp_id: 2,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.06,
            outline_group_id: 1,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 2. Colorful 3D Landmarks framing the arena
    spawn_sample(&mut world, SampleBlueprint {
        name: "WestEmeraldPillar".into(),
        tags: vec!["static".into(), "landmark".into()],
        transform: Transform {
            pos: [-3.8, 0.85, -2.4],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Cylinder {
                radius: 0.48,
                half_height: 0.85,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.10),
            splat_scale: 0.92,
            anisotropy: 0.22,
            jitter: 0.10,
        }),
        material: Some(PixelMaterialComp {
            color: [56, 214, 146],
            ramp_id: 1,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.05,
            outline_group_id: 10,
            ..Default::default()
        }),
        ..Default::default()
    });

    spawn_sample(&mut world, SampleBlueprint {
        name: "EastAmberObelisk".into(),
        tags: vec!["static".into(), "landmark".into()],
        transform: Transform {
            pos: [3.8, 1.0, -2.4],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::RoundBox {
                half_extents: [0.46, 1.0, 0.46],
                radius: 0.08,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.10),
            splat_scale: 0.92,
            anisotropy: 0.20,
            jitter: 0.10,
        }),
        material: Some(PixelMaterialComp {
            color: [248, 174, 58],
            ramp_id: 6,
            footprint: FootprintShape::Square,
            opacity: 0.98,
            color_noise: 0.05,
            outline_group_id: 11,
            ..Default::default()
        }),
        ..Default::default()
    });

    spawn_sample(&mut world, SampleBlueprint {
        name: "NorthCobaltArch".into(),
        tags: vec!["static".into(), "landmark".into()],
        transform: Transform {
            pos: [0.0, 0.72, -3.5],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Torus {
                major_radius: 0.78,
                minor_radius: 0.20,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.10),
            splat_scale: 0.92,
            anisotropy: 0.20,
            jitter: 0.08,
        }),
        material: Some(PixelMaterialComp {
            color: [72, 168, 250],
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.04,
            outline_group_id: 12,
            ..Default::default()
        }),
        ..Default::default()
    });

    spawn_sample(&mut world, SampleBlueprint {
        name: "SouthCoralMarker".into(),
        tags: vec!["static".into(), "landmark".into()],
        transform: Transform {
            pos: [0.0, 0.42, 3.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.42 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.10),
            splat_scale: 0.92,
            anisotropy: 0.18,
            jitter: 0.08,
        }),
        material: Some(PixelMaterialComp {
            color: [244, 96, 114],
            ramp_id: 7,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.05,
            outline_group_id: 13,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 3. Moving 3D Target (`FloatingBeacon`) anchored by `beacon_tag` WorldAnchor
    let beacon_id = spawn_sample(&mut world, SampleBlueprint {
        name: "FloatingBeacon".into(),
        tags: vec!["beacon".into(), "non_solid".into()],
        transform: Transform {
            pos: [0.0, 1.65, -1.6],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.42 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.09),
            splat_scale: 0.94,
            anisotropy: 0.18,
            jitter: 0.06,
        }),
        material: Some(PixelMaterialComp {
            color: [255, 224, 72],
            ramp_id: 5,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.03,
            outline_group_id: 20,
            ..Default::default()
        }),
        anim: Some(ProceduralAnimComp {
            mode: AnimMode::BobFloat,
            speed: 2.4,
            range: 0.22,
        }),
        ..Default::default()
    });

    // 4. Player 0 (`PlayerHeroP1`): KCC + PlayerInputComp (player_index: 0, block_when_ui_focused: true) + SDF body + HUD script
    let p1_id = spawn_sample(&mut world, SampleBlueprint {
        name: "PlayerHeroP1".into(),
        tags: vec!["player".into(), "player1".into(), "character".into()],
        transform: Transform {
            pos: [-1.8, 0.0, 0.8],
            rot_deg: [0.0, 180.0, 0.0],
            scale: [1.0; 3],
        },
        character_controller: Some(CharacterControllerComp {
            control_mode: CharacterControlMode::PlayerInput,
            radius: 0.32,
            height: 1.32,
            move_speed: 4.6,
            ..Default::default()
        }),
        player_input: Some(PlayerInputComp {
            player_index: 0,
            default_contexts: vec![ContextBindingEntry {
                context: "IMC_Gameplay".into(),
                priority: 0,
            }],
            auto_possess: true,
            block_when_ui_focused: true,
            paired_gamepad_slot: Some(0),
        }),
        script: Some(ScriptComp {
            script_path: UI_SANDBOX_HUD_MODULE.into(),
            enabled: true,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "PlayerHeroP1Body".into(),
        tags: vec!["player_visual".into()],
        parent: Some(p1_id),
        transform: Transform {
            pos: [0.0, 0.56, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Capsule {
                radius: 0.26,
                half_height: 0.32,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.085),
            splat_scale: 0.92,
            anisotropy: 0.20,
            jitter: 0.08,
        }),
        material: Some(PixelMaterialComp {
            color: [64, 178, 255],
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.04,
            outline_group_id: 30,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "PlayerHeroP1Head".into(),
        tags: vec!["player_visual".into()],
        parent: Some(p1_id),
        transform: Transform {
            pos: [0.0, 1.12, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.23 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.08),
            splat_scale: 0.92,
            anisotropy: 0.16,
            jitter: 0.05,
        }),
        material: Some(PixelMaterialComp {
            color: [240, 246, 255],
            ramp_id: 0,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.02,
            outline_group_id: 31,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 5. Player 1 (`PlayerHeroP2`): KCC + PlayerInputComp (player_index: 1) + distinct magenta/gold SDF body
    let p2_id = spawn_sample(&mut world, SampleBlueprint {
        name: "PlayerHeroP2".into(),
        tags: vec!["player".into(), "player2".into(), "character".into()],
        transform: Transform {
            pos: [1.8, 0.0, 0.8],
            rot_deg: [0.0, 180.0, 0.0],
            scale: [1.0; 3],
        },
        character_controller: Some(CharacterControllerComp {
            control_mode: CharacterControlMode::PlayerInput,
            radius: 0.32,
            height: 1.32,
            move_speed: 4.6,
            ..Default::default()
        }),
        player_input: Some(PlayerInputComp {
            player_index: 1,
            default_contexts: vec![ContextBindingEntry {
                context: "IMC_Gameplay".into(),
                priority: 0,
            }],
            auto_possess: true,
            block_when_ui_focused: true,
            paired_gamepad_slot: Some(1),
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "PlayerHeroP2Body".into(),
        tags: vec!["player_visual".into()],
        parent: Some(p2_id),
        transform: Transform {
            pos: [0.0, 0.56, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Capsule {
                radius: 0.26,
                half_height: 0.32,
            },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.085),
            splat_scale: 0.92,
            anisotropy: 0.20,
            jitter: 0.08,
        }),
        material: Some(PixelMaterialComp {
            color: [242, 86, 152],
            ramp_id: 7,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.04,
            outline_group_id: 32,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "PlayerHeroP2Head".into(),
        tags: vec!["player_visual".into()],
        parent: Some(p2_id),
        transform: Transform {
            pos: [0.0, 1.12, 0.0],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.23 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.08),
            splat_scale: 0.92,
            anisotropy: 0.16,
            jitter: 0.05,
        }),
        material: Some(PixelMaterialComp {
            color: [255, 224, 96],
            ramp_id: 5,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            color_noise: 0.03,
            outline_group_id: 33,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 6. UI Canvas #1 (`BaseHudCanvas`, layer_order = 0):
    //    Panel + Labels + ProgressBar + Image + Button + WorldAnchor + BottomRight underlay Button
    let mut base_canvas = UiCanvasComp {
        enabled: true,
        layer_order: 0,
        pixel_scale: 1,
        root: UiNode::root_container(),
        ..Default::default()
    };
    let mut hud_panel = UiNode::panel("hud_panel", UiAnchor::TopLeft, [12.0, 12.0], [260.0, 118.0]);
    hud_panel.bg_color = [16, 22, 36, 225];
    hud_panel.border_color = [112, 214, 255, 255];

    let mut title_lbl = UiNode::label(
        "hud_title_lbl",
        "UI + INPUT SANDBOX",
        UiAnchor::TopLeft,
        [10.0, 8.0],
    );
    title_lbl.font_scale = 1.5;
    title_lbl.text_color = [138, 224, 255, 255];
    hud_panel.children.push(title_lbl);

    let mut status_lbl = UiNode::label(
        "hud_status_lbl",
        "ACTION CLICKS: 0",
        UiAnchor::TopLeft,
        [10.0, 32.0],
    );
    status_lbl.font_scale = 1.5;
    status_lbl.text_color = [255, 238, 168, 255];
    hud_panel.children.push(status_lbl);

    hud_panel.children.push(UiNode::progress_bar(
        "hud_energy_bar",
        UiAnchor::TopLeft,
        [10.0, 58.0],
        [186.0, 20.0],
        0.25,
        [76, 232, 134, 255],
    ));

    let emblem_img = UiNode {
        id: "hud_emblem_img".to_string(),
        kind: UiNodeKind::Image,
        anchor: UiAnchor::TopRight,
        pos: [-10.0, 54.0],
        size: [36.0, 36.0],
        bg_color: [248, 186, 62, 255],
        border_color: [255, 240, 190, 255],
        border_width: 2.0,
        image_uri: Some("res://textures/ui_emblem.png".to_string()),
        ..Default::default()
    };
    hud_panel.children.push(emblem_img);

    let mut action_btn = UiNode::button(
        "hud_action_btn",
        "BOOST +25%",
        UiAnchor::BottomLeft,
        [10.0, -8.0],
        [160.0, 26.0],
    );
    action_btn.font_scale = 1.5;
    action_btn.on_click_event = Some("ui.sandbox.action".to_string());
    hud_panel.children.push(action_btn);
    base_canvas.root.children.push(hud_panel);

    // Overlapping lower-Z button at BottomRight [vw - 164 .. vw - 24, vh - 64 .. vh - 24]
    let mut underlay_btn = UiNode::button(
        "base_underlay_btn",
        "UNDERLAY",
        UiAnchor::BottomRight,
        [-24.0, -24.0],
        [140.0, 40.0],
    );
    underlay_btn.bg_color = [96, 48, 64, 230];
    underlay_btn.border_color = [248, 128, 148, 255];
    underlay_btn.font_scale = 1.5;
    underlay_btn.on_click_event = Some("ui.sandbox.underlay".to_string());
    base_canvas.root.children.push(underlay_btn);

    // WorldAnchor tracking `FloatingBeacon`
    let mut beacon_tag = UiNode::world_anchor(
        "beacon_tag",
        Some(beacon_id.0),
        [0.0, 0.85, 0.0],
        [126.0, 24.0],
    );
    beacon_tag.text = "BEACON 3D".to_string();
    beacon_tag.bg_color = [24, 28, 48, 225];
    beacon_tag.border_color = [255, 224, 84, 255];
    beacon_tag.text_color = [255, 236, 128, 255];
    beacon_tag.font_scale = 1.5;
    base_canvas.root.children.push(beacon_tag);

    spawn_sample(&mut world, SampleBlueprint {
        name: "BaseHudCanvas".into(),
        tags: vec!["ui".into(), "hud".into()],
        ui_canvas: Some(base_canvas),
        ..Default::default()
    });

    // 7. UI Canvas #2 (`ModalOverlayCanvas`, layer_order = 10):
    //    High-Z overlay whose `modal_confirm_btn` overlaps `base_underlay_btn` pixel-for-pixel at BottomRight!
    let mut modal_canvas = UiCanvasComp {
        enabled: true,
        layer_order: 10,
        pixel_scale: 1,
        root: UiNode::root_container(),
        ..Default::default()
    };
    let mut modal_panel = UiNode::panel(
        "modal_panel",
        UiAnchor::BottomRight,
        [-18.0, -18.0],
        [156.0, 74.0],
    );
    modal_panel.bg_color = [28, 36, 68, 238];
    modal_panel.border_color = [255, 206, 92, 255];

    let mut modal_lbl = UiNode::label(
        "modal_status_lbl",
        "MODAL READY",
        UiAnchor::TopLeft,
        [8.0, 6.0],
    );
    modal_lbl.font_scale = 1.5;
    modal_lbl.text_color = [255, 226, 120, 255];
    modal_panel.children.push(modal_lbl);

    let mut modal_btn = UiNode::button(
        "modal_confirm_btn",
        "CONFIRM",
        UiAnchor::BottomRight,
        [-6.0, -6.0],
        [140.0, 40.0],
    );
    modal_btn.bg_color = [44, 128, 92, 245];
    modal_btn.border_color = [144, 255, 196, 255];
    modal_btn.font_scale = 1.5;
    modal_btn.on_click_event = Some("ui.sandbox.modal_confirm".to_string());
    modal_panel.children.push(modal_btn);
    modal_canvas.root.children.push(modal_panel);

    spawn_sample(&mut world, SampleBlueprint {
        name: "ModalOverlayCanvas".into(),
        tags: vec!["ui".into(), "modal".into()],
        ui_canvas: Some(modal_canvas),
        ..Default::default()
    });

    // 8. Lighting & Framed Primary Camera
    spawn_sample(&mut world, SampleBlueprint {
        name: "SandboxSun".into(),
        tags: vec!["light".into(), "sun".into()],
        transform: Transform {
            pos: [6.0, 10.0, 7.0],
            rot_deg: [-44.0, 32.0, 0.0],
            scale: [1.0; 3],
        },
        directional_light: Some(DirectionalLightComp {
            color: [1.0, 0.96, 0.90],
            intensity: 1.25,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "BeaconGoldLight".into(),
        tags: vec!["light".into()],
        transform: Transform {
            pos: [0.0, 2.4, -1.6],
            ..Default::default()
        },
        point_light: Some(PointLightComp {
            color: [1.0, 0.86, 0.38],
            intensity: 2.6,
            radius: 6.0,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "SandboxSkyLight".into(),
        tags: vec!["light".into(), "sky".into()],
        sky_light: Some(SkyLightComp {
            zenith_color: [0.40, 0.58, 0.92],
            horizon_color: [0.30, 0.42, 0.64],
            ground_color: [0.16, 0.18, 0.26],
            intensity: 0.46,
            ..Default::default()
        }),
        ..Default::default()
    });
    spawn_sample(&mut world, SampleBlueprint {
        name: "MainCamera".into(),
        tags: vec!["camera".into(), "main".into()],
        transform: Transform {
            pos: [0.0, 6.8, 9.6],
            rot_deg: [-34.0, 0.0, 0.0],
            scale: [1.0; 3],
        },
        camera: Some(CameraComp {
            projection: ProjectionMode::Perspective,
            fov_y_deg: 42.0,
            ortho_half_height: 4.8,
            near: 0.1,
            far: 120.0,
            focus_distance: 11.5,
            is_primary: true,
            ..Default::default()

        }),
        ..Default::default()
    });

    world.rebuild_children_and_transforms();
    world
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::scene_doc::SceneDoc;

    #[test]
    fn ui_input_sandbox_ron_roundtrips_with_multicanvas_players_and_world_anchor() {
        let world = preset_ui_input_sandbox();
        let doc = SceneDoc::from_world(&world);
        let ron_text =
            ron::ser::to_string_pretty(&doc, ron::ser::PrettyConfig::default()).expect("RON ser");
        let parsed: SceneDoc = ron::from_str(&ron_text).expect("RON parse");
        assert_eq!(parsed.entities.len(), doc.entities.len());

        let rt = parsed.to_world();
        let mut canvas_layers = Vec::new();
        let mut player_indices = Vec::new();
        let mut beacon_entity = None;
        let mut anchor_target = None;

        for &id in rt.entity_ids() {
            let e = rt.hecs_entity(id).unwrap();
            let name = rt
                .entity_summary(id)
                .map(|s| s.name)
                .unwrap_or_default();
            if name == "FloatingBeacon" {
                beacon_entity = Some(id.0);
            }
            if let Ok(uc) = rt.ecs.get::<&UiCanvasComp>(e) {
                canvas_layers.push(uc.layer_order);
                if let Some(tag) = uc.find("beacon_tag") {
                    anchor_target = tag.world_entity;
                }
            }
            if let Ok(pi) = rt.ecs.get::<&PlayerInputComp>(e) {
                player_indices.push(pi.player_index);
            }
        }
        canvas_layers.sort();
        player_indices.sort();
        assert_eq!(canvas_layers, vec![0, 10]);
        assert_eq!(player_indices, vec![0, 1]);
        assert!(beacon_entity.is_some());
        assert_eq!(anchor_target, beacon_entity);
    }
}
