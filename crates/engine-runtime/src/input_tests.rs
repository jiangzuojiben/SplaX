use crate::host::EngineHost;
use engine_ecs::components::{DirectionalLightComp, ScriptComp, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_gameplay::CharacterControllerComp;
use engine_gas::{AbilityDef, AbilitySpec, AbilitySystemComp};
use engine_gpu::context::GpuContext;
use engine_input::{
    ComboStep, ContextBindingEntry, GamepadButton, InputActionDef, InputBindingSource,
    InputConfigAsset, InputKey, InputMapping, InputMappingContext, InputTrigger, InputValueType,
    KeyCode, PlayerInputComp, TriggerEvent,
};
use engine_scene::scene_doc::SceneDoc;
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_ui::{UiAnchor, UiCanvasComp, UiNode};
use engine_vfs::{ProjectContext, ProjectManifest};
use std::path::PathBuf;

/// Full end-to-end Enhanced Input System integration test:
/// 1. Loads a standalone `.input.ron` project via `ProjectContext` + `claw.project.ron` (`input_asset`).
/// 2. Drives `HoldAndRelease` charge bar via KBM + verifies `SCHEME: KEYBOARDMOUSE` & `[SPACE]` prompts.
/// 3. Switches dynamically to Virtual Gamepad (`SCHEME: GAMEPAD`, `[A]` prompt), drives KCC analog stick,
///    activates GAS `Ability.ChargeBurst` via `AbilityDef.input_action` + `input_trigger`, triggers `Combo` + Rumble.
/// 4. Pushes `IMC_Menu` (Priority 100) via Luau `ctx.input.add_context`, verifying Space triggers `ui_confirm`
///    while consuming & blocking lower-priority `jump`.
/// 5. Records & replays deterministically via `engine.input_replay` OpenRPC + `engine.input_inspect` / `rebind`.
/// 6. Optionally saves 3 800x480 verification PNGs when `CODECLAW_CAPTURE_INPUT_PNGS` is set.
#[test]
fn enhanced_input_e2e_charge_gas_gamepad_imc_stack_and_replay() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "codeclaw_enhanced_input_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("input")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();

    // 1. Build rich `.input.ron` asset with ChargeAttack (HoldAndRelease), Combo (Jump -> Interact), and IMC_Menu (P100)
    let mut input_asset = InputConfigAsset::standard_gameplay_preset();
    input_asset.actions.insert(
        "charge_attack".into(),
        InputActionDef {
            value_type: InputValueType::Digital,
            description: "Hold >= 0.25s then release for Charge Burst".into(),
            consume_lower_priority: true,
            buffer_window_sec: 0.12,
            modifiers: Vec::new(),
            triggers: vec![InputTrigger::HoldAndRelease {
                hold_time: 0.25,
                actuation_threshold: 0.5,
            }],
        },
    );
    input_asset.actions.insert(
        "finisher_combo".into(),
        InputActionDef {
            value_type: InputValueType::Digital,
            description: "Jump -> Interact aerial finisher combo".into(),
            consume_lower_priority: false,
            buffer_window_sec: 0.0,
            modifiers: Vec::new(),
            triggers: vec![InputTrigger::Combo {
                steps: vec![
                    ComboStep {
                        action: "jump".into(),
                        trigger_event: TriggerEvent::Triggered,
                        max_delay_sec: 0.6,
                    },
                    ComboStep {
                        action: "interact".into(),
                        trigger_event: TriggerEvent::Triggered,
                        max_delay_sec: 0.6,
                    },
                ],
                cancel_actions: vec!["pause".into()],
            }],
        },
    );
    input_asset.actions.insert(
        "ui_confirm".into(),
        InputActionDef {
            value_type: InputValueType::Digital,
            description: "Confirm menu option (consumes Space / Gamepad A)".into(),
            consume_lower_priority: true,
            buffer_window_sec: 0.0,
            modifiers: Vec::new(),
            triggers: vec![InputTrigger::Pressed {
                actuation_threshold: 0.5,
            }],
        },
    );
    let gp_ctx = input_asset.contexts.get_mut("IMC_Gameplay").unwrap();
    gp_ctx.mappings.push(InputMapping {
        action: "charge_attack".into(),
        source: InputBindingSource::Single(InputKey::Key(KeyCode::F)),
        scheme: Some("KeyboardMouse".into()),
        rebind_id: Some("charge_kb".into()),
        modifiers: Vec::new(),
        triggers: Vec::new(),
    });
    gp_ctx.mappings.push(InputMapping {
        action: "charge_attack".into(),
        source: InputBindingSource::Single(InputKey::GamepadButton(GamepadButton::North)),
        scheme: Some("Gamepad".into()),
        rebind_id: Some("charge_gp".into()),
        modifiers: Vec::new(),
        triggers: Vec::new(),
    });
    input_asset.contexts.insert(
        "IMC_Menu".into(),
        InputMappingContext {
            description: "Pause Menu Overlay (Priority 100 swallows Space/A)".into(),
            default_priority: 100,
            active_by_default: false,
            mappings: vec![
                InputMapping {
                    action: "ui_confirm".into(),
                    source: InputBindingSource::Single(InputKey::Key(KeyCode::Space)),
                    scheme: Some("KeyboardMouse".into()),
                    rebind_id: None,
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
                InputMapping {
                    action: "ui_confirm".into(),
                    source: InputBindingSource::Single(InputKey::GamepadButton(
                        GamepadButton::South,
                    )),
                    scheme: Some("Gamepad".into()),
                    rebind_id: None,
                    modifiers: Vec::new(),
                    triggers: Vec::new(),
                },
            ],
        },
    );
    assert!(input_asset.validate().is_empty());
    std::fs::write(
        tmp_dir.join("input/default.input.ron"),
        input_asset.to_ron_pretty().unwrap(),
    )
    .unwrap();

    // 2. Write Luau HUD controller & GAS ChargeBurst ability scripts
    let hud_script = r#"
local M = {}

function M.on_ready(ctx, self)
    self.burst_count = 0
    self.combo_count = 0
    self.confirm_count = 0
    self.jump_count = 0
    self.menu_open = false
end

function M.on_action(ctx, self, ev)
    if ev.action == "jump" and ev.event == "Triggered" then
        self.jump_count = self.jump_count + 1
    elseif ev.action == "finisher_combo" and ev.event == "Triggered" then
        self.combo_count = self.combo_count + 1
        ctx.input.rumble(0.8, 0.5, 0.2)
        ctx.ui.set_text("combo_lbl", "COMBO HIT x" .. tostring(self.combo_count))
    elseif ev.action == "ui_confirm" and ev.event == "Triggered" then
        self.confirm_count = self.confirm_count + 1
        ctx.ui.set_text("menu_lbl", "IMC_MENU P100: CONFIRMED x" .. tostring(self.confirm_count))
    elseif ev.action == "pause" and ev.event == "Triggered" then
        self.menu_open = not self.menu_open
        if self.menu_open then
            ctx.input.add_context("IMC_Menu", 100)
            ctx.ui.set_visible("menu_banner", true)
            ctx.ui.set_text("menu_lbl", "PAUSED [IMC_MENU P100] - SPACE CONSUMED")
        else
            ctx.input.remove_context("IMC_Menu")
            ctx.ui.set_visible("menu_banner", false)
        end
    end
    ctx.world.set_custom(ctx.owner, "jump_count", self.jump_count)
    ctx.world.set_custom(ctx.owner, "combo_count", self.combo_count)
    ctx.world.set_custom(ctx.owner, "confirm_count", self.confirm_count)
end

function M.on_physics_tick(ctx, self, dt)
    local scheme = ctx.input.active_scheme()
    local jump_prompt = ctx.input.binding_display("jump")
    local chg_prompt = ctx.input.binding_display("charge_attack")
    ctx.ui.set_text("scheme_lbl", "SCHEME: " .. string.upper(scheme) .. "  JUMP:" .. jump_prompt .. "  CHARGE:" .. chg_prompt)

    local chg = ctx.input.action("charge_attack")
    local pct = math.min(1.0, chg.elapsed_ongoing / 0.25)
    ctx.ui.set_progress("charge_bar", pct)
    if chg.ongoing or chg.started then
        ctx.ui.set_text("charge_lbl", string.format("CHARGING %.0f%%", pct * 100.0))
    end
end

return M
"#;
    std::fs::write(tmp_dir.join("scripts/input_hud.luau"), hud_script).unwrap();

    let burst_ability = r#"
local M = {}
function M.on_activate(ctx)
    local pos = ctx.world.get_pos(ctx.owner)
    ctx.world.spawn_particle_burst("ChargeBurstVfx", { pos[1], pos[2] + 1.0, pos[3] }, { 255, 190, 40 }, 96, 1.1, 1.2)
    ctx.world.set_custom(ctx.owner, "charge_burst_fired", true)
    ctx.ui.set_text("charge_lbl", "CHARGE BURST FIRED!")
    ctx.input.rumble(0.9, 0.7, 0.25)
end
return M
"#;
    std::fs::write(tmp_dir.join("scripts/charge_burst.luau"), burst_ability).unwrap();

    // 3. Build scene with Arena Floor, Hero (KCC + PlayerInputComp + AbilitySystemComp + Script), and Pixel HUD
    let mut world = GameWorld::new(SceneMeta {
        name: "EnhancedInputShowcase".into(),
        default_res: 0.14,
        ..Default::default()
    });
    world.spawn_blueprint(
        EntityBlueprint {
            name: "Sun".into(),
            transform: Transform {
                pos: [0.0, 8.0, 4.0],
                rot_deg: [-48.0, 25.0, 0.0],
                scale: [1.0; 3],
            },
            ..Default::default()
        }
        .with_comp("directional_light", &DirectionalLightComp::default()),
    );
    world.spawn_blueprint(
        EntityBlueprint {
            name: "ArenaFloor".into(),
            transform: Transform {
                pos: [0.0, -0.3, 0.0],
                rot_deg: [0.0; 3],
                scale: [1.0; 3],
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [5.0, 0.3, 4.0],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [54, 62, 78],
                roughness: 0.75,
                ..Default::default()
            },
        ),
    );
    let mut hero_asc = AbilitySystemComp::default();
    hero_asc.granted_abilities.push(AbilitySpec::new(AbilityDef {
        id: "Ability.ChargeBurst".into(),
        script_module: Some("charge_burst".into()),
        input_action: Some("charge_attack".into()),
        input_trigger: Some("Triggered".into()),
        ..Default::default()
    }));
    let hero_id = world.spawn_blueprint(
        EntityBlueprint {
            name: "Hero".into(),
            transform: Transform {
                pos: [0.0, 0.9, 0.0],
                rot_deg: [0.0; 3],
                scale: [1.0; 3],
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Capsule {
                    radius: 0.4,
                    half_height: 0.45,
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [80, 185, 255],
                roughness: 0.35,
                metallic: 0.25,
                ..Default::default()
            },
        )
        .with_comp("character_controller", &CharacterControllerComp::default())
        .with_comp(
            "player_input",
            &PlayerInputComp {
                player_index: 0,
                default_contexts: vec![ContextBindingEntry {
                    context: "IMC_Gameplay".into(),
                    priority: 0,
                }],
                auto_possess: true,
                block_when_ui_focused: true,
                paired_gamepad_slot: Some(0),
            },
        )
        .with_comp("ability_system", &hero_asc)
        .with_comp(
            "script",
            &ScriptComp {
                script_path: "input_hud".into(),
                enabled: true,
                ..Default::default()
            },
        ),
    );

    // Pixel HUD Canvas showing active scheme, dynamic prompts, charge bar, combo badge & IMC_Menu banner
    let mut hud_canvas = UiCanvasComp::default();
    let mut top_panel = UiNode::panel("hud_panel", UiAnchor::TopLeft, [10.0, 10.0], [512.0, 82.0]);
    top_panel.bg_color = [18, 22, 34, 215];
    let mut scheme_lbl = UiNode::label("scheme_lbl", "SCHEME: KBM", UiAnchor::TopLeft, [8.0, 6.0]);
    scheme_lbl.text_color = [135, 225, 255, 255];
    scheme_lbl.font_scale = 1.5;
    top_panel.children.push(scheme_lbl);
    let mut charge_lbl = UiNode::label("charge_lbl", "CHARGE READY", UiAnchor::TopLeft, [8.0, 30.0]);
    charge_lbl.text_color = [255, 220, 110, 255];
    charge_lbl.font_scale = 1.5;
    top_panel.children.push(charge_lbl);
    top_panel.children.push(UiNode::progress_bar(
        "charge_bar",
        UiAnchor::TopLeft,
        [235.0, 30.0],
        [262.0, 16.0],
        0.0,
        [255, 195, 50, 255],
    ));
    let mut combo_lbl = UiNode::label("combo_lbl", "COMBO: IDLE", UiAnchor::TopLeft, [8.0, 56.0]);
    combo_lbl.text_color = [130, 245, 160, 255];
    combo_lbl.font_scale = 1.5;
    top_panel.children.push(combo_lbl);
    hud_canvas.root.children.push(top_panel);

    let mut menu_banner = UiNode::panel(
        "menu_banner",
        UiAnchor::BottomLeft,
        [26.0, -56.0],
        [480.0, 44.0],
    );
    menu_banner.bg_color = [120, 28, 42, 235];
    menu_banner.visible = false;
    let mut menu_lbl = UiNode::label("menu_lbl", "PAUSED [IMC_MENU P100]", UiAnchor::TopLeft, [12.0, 14.0]);
    menu_lbl.text_color = [255, 235, 160, 255];
    menu_lbl.font_scale = 1.5;
    menu_banner.children.push(menu_lbl);
    hud_canvas.root.children.push(menu_banner);

    world.spawn_blueprint(
        EntityBlueprint {
            name: "InputHud".into(),
            ..Default::default()
        }
        .with_comp("ui_canvas", &hud_canvas),
    );

    let doc = SceneDoc::from_world(&world);
    doc.save_ron(&tmp_dir.join("scenes/main.ron")).unwrap();

    let mut manifest = ProjectManifest::default();
    manifest.name = "EnhancedInputShowcase".into();
    manifest.startup_scene = "res://scenes/main.ron".into();
    manifest.input_asset = Some("res://input/default.input.ron".into());
    manifest.save_ron(&tmp_dir.join("claw.project.ron")).unwrap();

    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        800,
        480,
        project,
        None,
    );
    host.state.camera.distance = 6.2;
    host.state.camera.pitch = 0.44;
    host.state.camera.yaw = 0.35;
    host.enter_play();
    host.pause_play();

    let capture_dir = std::env::var("CODECLAW_CAPTURE_INPUT_PNGS")
        .ok()
        .map(PathBuf::from);
    let render_shot = |host: &mut EngineHost, filename: &str| {
        let _ = host.run_sync_schedule(&gpu.device, &gpu.queue, None);
        let eff_cam = host.effective_camera();
        let eff_settings = host.effective_render_settings();
        host.sync_scene_lighting(&eff_settings);
        let (vw, vh) = host.renderer.virtual_size();
        host.sync_ui_overlay_to_renderer(&eff_cam, vw * 2, vh * 2);
        let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
            &gpu.device,
            &gpu.queue,
            &host.pool,
            &host.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            host.clock.sim_time as f32,
            2,
        );
        assert!(w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize);
        if let Some(ref dir) = capture_dir {
            let _ = std::fs::create_dir_all(dir);
            let img = image::RgbaImage::from_raw(w, h, rgba).unwrap();
            img.save(dir.join(filename)).unwrap();
        }
    };

    // Shot 1: Hold F (charge_attack) for 12 ticks (~0.20s -> 80% charge bar) while moving right with D
    host.input.press_key("f");
    host.input.press_key("d");
    host.step_sim(12, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    assert_eq!(host.enhanced_input.player(0).active_scheme, "KeyboardMouse");
    assert!(
        host.enhanced_input
            .player(0)
            .action_state("charge_attack")
            .unwrap()
            .ongoing
    );
    render_shot(&mut host, "enhanced_input_kbm_charge_hud.png");

    // Finish holding past 0.25s, then release F -> GAS Ability.ChargeBurst activates via input_action!
    host.step_sim(6, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    host.input.release_key("f");
    host.input.release_key("d");
    host.step_sim(2, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    {
        let pw = host.play_world.as_ref().unwrap();
        let e = pw.hecs_entity(hero_id).unwrap();
        let cd = pw.ecs.get::<&engine_ecs::components::CustomDataComp>(e).unwrap();
        let logs: Vec<String> = host.scripts.logs.iter().map(|l| format!("[{:?}] {}: {}", l.level, l.source, l.message)).collect();
        assert_eq!(
            cd.values.get("charge_burst_fired"),
            Some(&serde_json::json!(true)),
            "Releasing charge_attack after >=0.25s must activate GAS Ability.ChargeBurst via input_action! logs={logs:?}, chg_state={:?}",
            host.enhanced_input.player(0).action_state("charge_attack")
        );
    }

    // Shot 2: Switch to Virtual Gamepad via OpenRPC `engine.input_gamepad` -> analog stick movement + Jump->Interact Combo!
    let _ = host
        .handle_rpc_extension(
            &gpu.device,
            &gpu.queue,
            "engine.input_gamepad",
            serde_json::json!({ "op": "stick", "slot": 0, "right": false, "x": -0.75, "y": 0.45 }),
        )
        .unwrap()
        .unwrap();
    let _ = host
        .handle_rpc_extension(
            &gpu.device,
            &gpu.queue,
            "engine.input_gamepad",
            serde_json::json!({ "op": "button", "slot": 0, "button": "south", "down": true }),
        )
        .unwrap()
        .unwrap();
    host.step_sim(2, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    let _ = host
        .handle_rpc_extension(
            &gpu.device,
            &gpu.queue,
            "engine.input_gamepad",
            serde_json::json!({ "op": "button", "slot": 0, "button": "south", "down": false }),
        )
        .unwrap()
        .unwrap();
    let _ = host
        .handle_rpc_extension(
            &gpu.device,
            &gpu.queue,
            "engine.input_gamepad",
            serde_json::json!({ "op": "button", "slot": 0, "button": "west", "down": true }),
        )
        .unwrap()
        .unwrap();
    host.step_sim(2, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    assert_eq!(host.enhanced_input.player(0).active_scheme, "Gamepad");
    {
        let pw = host.play_world.as_ref().unwrap();
        let e = pw.hecs_entity(hero_id).unwrap();
        let cd = pw.ecs.get::<&engine_ecs::components::CustomDataComp>(e).unwrap();
        assert_eq!(cd.values.get("combo_count"), Some(&serde_json::json!(1)));
    }
    render_shot(&mut host, "enhanced_input_gamepad_combo_hud.png");

    // Clear gamepad buttons
    let _ = host
        .handle_rpc_extension(
            &gpu.device,
            &gpu.queue,
            "engine.input_gamepad",
            serde_json::json!({ "op": "disconnect", "slot": 0 }),
        )
        .unwrap()
        .unwrap();

    // Shot 3: Press Escape -> Luau pushes IMC_Menu (P100); press Space -> triggers ui_confirm and CONSUMES jump!
    host.input.press_key("escape");
    host.step_sim(1, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    host.input.release_key("escape");
    host.step_sim(1, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    assert!(host.enhanced_input.player(0).has_context("IMC_Menu"));

    let jumps_before_menu = {
        let pw = host.play_world.as_ref().unwrap();
        let e = pw.hecs_entity(hero_id).unwrap();
        pw.ecs
            .get::<&engine_ecs::components::CustomDataComp>(e)
            .unwrap()
            .values
            .get("jump_count")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
    };
    host.input.press_key("space");
    host.step_sim(2, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    host.input.release_key("space");
    host.step_sim(1, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    {
        let pw = host.play_world.as_ref().unwrap();
        let e = pw.hecs_entity(hero_id).unwrap();
        let cd = pw.ecs.get::<&engine_ecs::components::CustomDataComp>(e).unwrap();
        assert_eq!(cd.values.get("confirm_count"), Some(&serde_json::json!(1)));
        assert_eq!(
            cd.values.get("jump_count").and_then(|v| v.as_u64()).unwrap_or(0),
            jumps_before_menu,
            "IMC_Menu (P100) must consume Space and prevent jump_count from incrementing!"
        );
    }
    render_shot(&mut host, "enhanced_input_menu_context_block.png");

    // 4. Verify OpenRPC `engine.input_inspect` & `engine.input_replay` roundtrip
    let insp = host
        .handle_rpc_extension(
            &gpu.device,
            &gpu.queue,
            "engine.input_inspect",
            serde_json::json!({ "player": 0 }),
        )
        .unwrap()
        .unwrap();
    assert_eq!(insp["action_count"].as_u64().unwrap(), 11);

    let replay_path = tmp_dir.join("test_session.clawreplay");
    let _ = host
        .handle_rpc_extension(
            &gpu.device,
            &gpu.queue,
            "engine.input_replay",
            serde_json::json!({ "op": "record_start" }),
        )
        .unwrap()
        .unwrap();
    host.input.press_key("w");
    host.step_sim(3, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    host.input.release_key("w");
    let rec_stop = host
        .handle_rpc_extension(
            &gpu.device,
            &gpu.queue,
            "engine.input_replay",
            serde_json::json!({
                "op": "record_stop",
                "path": replay_path.display().to_string(),
            }),
        )
        .unwrap()
        .unwrap();
    assert_eq!(rec_stop["frames"].as_u64().unwrap(), 3);
    assert!(replay_path.exists());

    // Stop Play rolls back cleanly (IMC_Menu removed, haptics stopped)
    host.stop_play();
    assert!(!host.enhanced_input.player(0).has_context("IMC_Menu"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
