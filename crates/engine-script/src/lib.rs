pub mod aot_js;
pub mod authoring_ptc;
pub mod commands;
pub mod editor_hooks;
#[cfg(feature = "mlua-native")]
pub mod gas_bridge;
pub mod reloader;
#[cfg(feature = "mlua-native")]
pub mod sdk_bridge;
pub mod snapshot;
pub mod spatial;
pub mod stubs;
#[cfg(feature = "mlua-native")]
pub mod tasks;
#[cfg(feature = "mlua-native")]
pub mod vm;
#[cfg(not(feature = "mlua-native"))]
pub mod web_sidecar;

pub use aot_js::{AotJsBundle, transpile_luau_module_to_js, transpile_project_scripts_to_static_js};
pub use authoring_ptc::{AuthoringPtcHost, PtcLimits, PtcRunOutput, run_authoring_ptc};
pub use commands::{
    BonePoseBatchEntry, DynamicSplatPointDto, MAX_POSE_BATCH_BONES, ScriptAudioAction,
    ScriptBusEvent, ScriptCameraAction, ScriptCommand, ScriptContactAction, ScriptDebugAction,
    ScriptInputAction, ScriptLogEntry, ScriptLogLevel, ScriptPaintAction, ScriptRenderExtCmd,
    ScriptSceneAction, ScriptSequenceAction, ScriptSplatActiveCountCmd, ScriptSplatPatchCmd,
    ScriptStepOutput, ScriptTextureCmd, ScriptVfxAction, ScriptWaterAction, ScriptWindAction,
};
pub use editor_hooks::{
    EditorScriptAction, EditorScriptHost, EditorViewerSnapshot, RelatedAssetAction,
    RelatedAssetLink,
};
pub use reloader::ScriptHotReloader;
pub use snapshot::{
    EnhancedInputSnapshot, MAX_SPRING_ARM_PROBES_PER_FRAME, PlayerInputSnapshot, ScriptBackendKind,
    ScriptRuntimeSnapshot, SpringArmProbeProvider, normalize_module_name,
};
pub use spatial::{SpatialCastFilter, SpatialCastHit, SpatialQueryFactory, SpatialQueryProvider};
pub use stubs::{
    ScriptSymbolDiagnostic, generate_luau_type_stubs, generate_luaurc_json,
    validate_script_sdk_symbols,
};
#[cfg(feature = "mlua-native")]
pub use tasks::{RunningAbilityTask, TaskWaitCondition};
#[cfg(feature = "mlua-native")]
pub use vm::LuauRuntime;
#[cfg(not(feature = "mlua-native"))]
pub use web_sidecar::LuauRuntime;

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::components::{ScriptComp, ScriptValue, Transform};
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_gas::{
        AbilityDef, AbilitySystemComp, DurationPolicy, GameplayEffectDef, GameplayEffectModifier,
        GameplayEvent, GameplayTag, ModifierMagnitude, ModifierOp,
    };
    use std::collections::{BTreeMap, HashSet};

    fn test_world() -> GameWorld {
        engine_scene::plugins::ensure_builtin_components_registered();
        GameWorld::new(SceneMeta::default())
    }

    #[test]
    fn luau_sandbox_blocks_unsafe_globals_and_interrupt_catches_infinite_loop() {
        let mut rt = LuauRuntime::new("scripts").expect("LuauRuntime::new");
        rt.set_interrupt_limit(10_000);
        rt.register_inline_module(
            "test/sandbox_probe",
            r#"
            local M = {}
            function M.on_init(ctx)
                if io ~= nil or os ~= nil or dofile ~= nil then
                    error("sandbox escaped!")
                end
                ctx.log("sandbox_ok")
            end
            return M
            "#,
        );
        rt.register_inline_module(
            "test/infinite_loop",
            r#"
            local M = {}
            function M.on_init(ctx)
                while true do end
            end
            return M
            "#,
        );

        assert!(normalize_module_name("../secret").is_err());
        assert!(normalize_module_name("C:/Windows/win.ini").is_err());

        let mut world = test_world();
        world.spawn_blueprint(
            EntityBlueprint {
                name: "SafeActor".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "test/sandbox_probe".into(),
                    enabled: true,
                    params: BTreeMap::new(),
                },
            ),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "RunawayActor".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "test/infinite_loop".into(),
                    enabled: true,
                    params: BTreeMap::new(),
                },
            ),
        );

        let out = rt.step_tick(&mut world, 1.0 / 60.0, 0.0, &HashSet::new(), &HashSet::new());
        assert!(out.logs.iter().any(|l| l.message == "sandbox_ok"));
        assert!(
            out.logs
                .iter()
                .any(|l| l.level == ScriptLogLevel::Error && l.message.contains("budget exceeded")),
            "Infinite loop must be caught cleanly by set_interrupt watchdog, logs={:?}",
            out.logs
        );
    }

    #[test]
    fn luau_ability_coroutine_wait_delay_commit_and_mpm_impulse() {
        let mut rt = LuauRuntime::new("scripts").expect("LuauRuntime::new");
        rt.register_inline_module(
            "abilities/test_slam",
            r#"
            local Ability = {}
            function Ability.on_activate(ctx)
                ctx.cue("Cue.Charge", { pos = ctx.world.get_pos(ctx.owner) })
                ctx.task.wait_delay(0.25)
                local ok = ctx.commit_ability()
                if not ok then return end
                local p = ctx.world.get_pos(ctx.owner)
                ctx.physics.apply_impulse(p, { 0, 7.5, 0 }, 3.0)
                local hits = ctx.world.query_radius(p, 3.0, ctx.owner)
                for _, tid in ipairs(hits) do
                    ctx.gas.apply_effect(tid, {
                        id = "GE.SlamHit",
                        policy = "Instant",
                        modifiers = {
                            { attr = "Health", op = "Add", source_attr = "AttackPower", coeff = -1.5, bias = -5.0 },
                        },
                    })
                    ctx.gas.apply_effect(tid, {
                        id = "GE.SlamStun",
                        duration = 1.5,
                        granted_tags = { "State.Debuff.Stun" },
                    })
                end
            end
            function Ability.on_end(ctx, cancelled)
                ctx.log("slam_end:" .. tostring(cancelled))
            end
            return Ability
            "#,
        );

        let mut world = GameWorld::new(SceneMeta::default());
        let mut hero_asc = AbilitySystemComp::combat_starter(100.0, 60.0, 20.0);
        hero_asc.grant_ability(AbilityDef {
            id: "Ability.TestSlam".into(),
            script_module: Some("abilities/test_slam".into()),
            ability_tags: vec![GameplayTag::new("Ability.Combat.Slam")],
            activation_owned_tags: vec![GameplayTag::new("State.Action.Channeling")],
            activation_blocked_tags: vec![
                GameplayTag::new("State.Debuff.Stun"),
                GameplayTag::new("Cooldown.TestSlam"),
            ],
            cost_effect: Some(GameplayEffectDef {
                id: "GE.SlamCost".into(),
                duration_policy: DurationPolicy::Instant,
                modifiers: vec![GameplayEffectModifier {
                    attribute: "Mana".into(),
                    op: ModifierOp::Add,
                    magnitude: ModifierMagnitude::ScalableFloat { value: -25.0 },
                }],
                ..Default::default()
            }),
            cooldown_effect: Some(GameplayEffectDef {
                id: "GE.SlamCD".into(),
                duration_policy: DurationPolicy::Duration(3.0),
                granted_tags: vec![GameplayTag::new("Cooldown.TestSlam")],
                ..Default::default()
            }),
            ..Default::default()
        });
        engine_scene::plugins::ensure_builtin_components_registered();
        let hero = world.spawn_blueprint(
            EntityBlueprint {
                name: "Hero".into(),
                transform: Transform {
                    pos: [0.0, 0.5, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("ability_system", &hero_asc),
        );
        let dummy = world.spawn_blueprint(
            EntityBlueprint {
                name: "Dummy".into(),
                transform: Transform {
                    pos: [1.5, 0.5, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "ability_system",
                &AbilitySystemComp::combat_starter(100.0, 0.0, 0.0),
            ),
        );

        // Activate -> yields on wait_delay(0.25), Mana NOT yet spent, Channeling tag IS active!
        let (_, _) = rt
            .try_activate_ability(&mut world, hero, "Ability.TestSlam", None, 0.0)
            .expect("activate");
        assert_eq!(rt.running_task_count(), 1);
        {
            let asc = world.ecs.get::<&AbilitySystemComp>(world.hecs_entity(hero).unwrap()).unwrap();
            assert!(asc.has_tag(&GameplayTag::new("State.Action.Channeling")));
            assert!((asc.attributes.get_base("Mana").unwrap() - 60.0).abs() < 1e-4);
        }

        // Step 10 frames (0.166s < 0.25s) -> still channeling
        for i in 0..10 {
            let out = rt.step_tick(&mut world, 1.0 / 60.0, i as f32 / 60.0, &HashSet::new(), &HashSet::new());
            assert!(out.impulses.is_empty());
        }
        assert_eq!(rt.running_task_count(), 1);

        // Step 10 more frames (total 0.333s > 0.25s) -> coroutine resumes, commits cost/CD, fires impulse & damages Dummy!
        let mut total_impulses = 0;
        let mut saw_end = false;
        for i in 10..20 {
            let out = rt.step_tick(&mut world, 1.0 / 60.0, i as f32 / 60.0, &HashSet::new(), &HashSet::new());
            total_impulses += out.impulses.len();
            if out.logs.iter().any(|l| l.message == "slam_end:false") {
                saw_end = true;
            }
        }
        assert_eq!(rt.running_task_count(), 0);
        assert_eq!(total_impulses, 1);
        assert!(saw_end);

        // Verify Hero spent 25 Mana (60 -> 35), lost Channeling tag, and entered Cooldown.TestSlam
        {
            let asc = world.ecs.get::<&AbilitySystemComp>(world.hecs_entity(hero).unwrap()).unwrap();
            assert!(!asc.has_tag(&GameplayTag::new("State.Action.Channeling")));
            assert!(asc.has_tag(&GameplayTag::new("Cooldown.TestSlam")));
            assert!((asc.attributes.get_base("Mana").unwrap() - 35.0).abs() < 1e-3);
        }
        // Verify Dummy took -1.5 * 20 - 5 = -35 damage (100 -> 65) and got Stunned!
        {
            let asc = world.ecs.get::<&AbilitySystemComp>(world.hecs_entity(dummy).unwrap()).unwrap();
            assert!((asc.attributes.get_base("Health").unwrap() - 65.0).abs() < 1e-3);
            assert!(asc.has_tag(&GameplayTag::new("State.Debuff.Stun")));
        }
    }

    #[test]
    fn luau_ability_coroutine_cancelled_by_stun_runs_on_end_cancelled() {
        let mut rt = LuauRuntime::new("scripts").expect("LuauRuntime::new");
        rt.register_inline_module(
            "abilities/channel_spell",
            r#"
            local Ability = {}
            function Ability.on_activate(ctx)
                ctx.task.wait_delay(2.0)
                ctx.log("should_not_reach")
            end
            function Ability.on_end(ctx, cancelled)
                ctx.log("ended_cancelled=" .. tostring(cancelled))
            end
            return Ability
            "#,
        );

        let mut world = test_world();
        let mut asc = AbilitySystemComp::combat_starter(100.0, 50.0, 10.0);
        asc.grant_ability(AbilityDef {
            id: "Ability.Channel".into(),
            script_module: Some("abilities/channel_spell".into()),
            activation_owned_tags: vec![GameplayTag::new("State.Action.Channeling")],
            activation_blocked_tags: vec![GameplayTag::new("State.Debuff.Stun")],
            ..Default::default()
        });
        let hero = world.spawn_blueprint(
            EntityBlueprint {
                name: "Caster".into(),
                ..Default::default()
            }
            .with_comp("ability_system", &asc),
        );

        rt.try_activate_ability(&mut world, hero, "Ability.Channel", None, 0.0)
            .expect("activate");
        assert_eq!(rt.running_task_count(), 1);

        // Apply Stun externally -> next tick must cancel the coroutine & call on_end(ctx, true)!
        {
            let mut a = world.ecs.get::<&mut AbilitySystemComp>(world.hecs_entity(hero).unwrap()).unwrap();
            a.add_loose_tag(&GameplayTag::new("State.Debuff.Stun"));
        }
        let out = rt.step_tick(&mut world, 0.05, 0.05, &HashSet::new(), &HashSet::new());
        assert_eq!(rt.running_task_count(), 0);
        assert!(out.logs.iter().any(|l| l.message == "ended_cancelled=true"));
        assert!(!out.logs.iter().any(|l| l.message == "should_not_reach"));
        let a = world.ecs.get::<&AbilitySystemComp>(world.hecs_entity(hero).unwrap()).unwrap();
        assert!(!a.has_tag(&GameplayTag::new("State.Action.Channeling")));
    }

    #[test]
    fn luau_wait_event_and_custom_execution_calc_and_script_params() {
        let mut rt = LuauRuntime::new("scripts").expect("LuauRuntime::new");
        rt.register_inline_module(
            "calcs/damage_calc",
            r#"
            local M = {}
            function M.armor_mitigated(src, dst, sbc)
                local raw = (src.AttackPower or 10) * (sbc["Data.Scale"] or 1.0)
                local armor = dst.Armor or 0
                local mitigated = raw * (100.0 / (100.0 + armor))
                return -mitigated
            end
            return M
            "#,
        );
        rt.register_inline_module(
            "abilities/combo_wait",
            r#"
            local A = {}
            function A.on_activate(ctx)
                local ev = ctx.task.wait_event("Event.Combo.Confirm")
                ctx.log("combo_mag=" .. tostring(ev.magnitude))
            end
            return A
            "#,
        );
        rt.register_inline_module(
            "behaviors/mover",
            r#"
            local B = {}
            function B.on_tick(ctx, dt)
                local spd = ctx.params.speed or 1.0
                ctx.world.translate(ctx.owner, { spd * dt, 0, 0 })
            end
            return B
            "#,
        );

        let mut world = test_world();
        let mut hero_asc = AbilitySystemComp::combat_starter(100.0, 50.0, 40.0);
        hero_asc.grant_ability(AbilityDef {
            id: "Ability.Combo".into(),
            script_module: Some("abilities/combo_wait".into()),
            ..Default::default()
        });
        let hero = world.spawn_blueprint(
            EntityBlueprint {
                name: "Hero".into(),
                ..Default::default()
            }
            .with_comp("ability_system", &hero_asc)
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "behaviors/mover".into(),
                    enabled: true,
                    params: BTreeMap::from([("speed".into(), ScriptValue::Number(2.0))]),
                },
            ),
        );
        let mut boss_asc = AbilitySystemComp::combat_starter(200.0, 0.0, 0.0);
        boss_asc.attributes.set_base("Armor", 100.0); // 50% mitigation!
        let boss = world.spawn_blueprint(
            EntityBlueprint {
                name: "Boss".into(),
                ..Default::default()
            }
            .with_comp("ability_system", &boss_asc),
        );

        // 1. Custom ExecutionCalculation: AttackPower=40 * Scale=2.0 = 80, Armor=100 -> -40 HP (200 -> 160)
        let ge = GameplayEffectDef {
            id: "GE.MitigatedHit".into(),
            duration_policy: DurationPolicy::Instant,
            modifiers: vec![GameplayEffectModifier {
                attribute: "Health".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::CustomCalc {
                    function_name: "calcs/damage_calc:armor_mitigated".into(),
                    fallback: -1.0,
                },
            }],
            ..Default::default()
        };
        let mut sbc = BTreeMap::new();
        sbc.insert("Data.Scale".to_string(), 2.0);
        rt.apply_effect_with_custom_calc(&mut world, hero, boss, ge, sbc)
            .expect("custom calc apply");
        {
            let ba = world.ecs.get::<&AbilitySystemComp>(world.hecs_entity(boss).unwrap()).unwrap();
            assert!((ba.attributes.get_base("Health").unwrap() - 160.0).abs() < 1e-3);
        }

        // 2. Coroutine wait_event + ScriptComp on_tick movement
        rt.try_activate_ability(&mut world, hero, "Ability.Combo", None, 0.0)
            .expect("combo activate");
        rt.send_gameplay_event(GameplayEvent {
            tag: GameplayTag::new("Event.Combo.Confirm"),
            instigator: hero.0,
            target: hero.0,
            magnitude: 3.5,
            payload: serde_json::json!({ "hit": 2 }),
        });
        let out = rt.step_tick(&mut world, 0.5, 0.5, &HashSet::new(), &HashSet::new());
        assert_eq!(rt.running_task_count(), 0);
        assert!(out.logs.iter().any(|l| l.message == "combo_mag=3.5"));
        let tr = world.ecs.get::<&Transform>(world.hecs_entity(hero).unwrap()).unwrap();
        assert!((tr.pos[0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn luau_disk_hot_reload_and_require_and_syntax_check() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_luau_hotreload_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("behaviors")).unwrap();
        std::fs::create_dir_all(tmp.join("lib")).unwrap();

        std::fs::write(
            tmp.join("lib/helper.luau"),
            "return { mult = function(x) return x * 3 end }\n",
        )
        .unwrap();
        let mod_file = tmp.join("behaviors/ticker.luau");
        std::fs::write(
            &mod_file,
            r#"
            local helper = require("lib/helper")
            local M = {}
            function M.on_tick(ctx, dt)
                ctx.log("v1:" .. tostring(helper.mult(2)))
            end
            return M
            "#,
        )
        .unwrap();

        let mut rt = LuauRuntime::new(&tmp).expect("LuauRuntime");
        assert!(rt.check_syntax("local x: number = 1 return x", "ok").is_ok());
        assert!(rt.check_syntax("function broken(", "bad").is_err());

        let mut world = test_world();
        world.spawn_blueprint(
            EntityBlueprint {
                name: "Ticker".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "behaviors/ticker".into(),
                    enabled: true,
                    params: BTreeMap::new(),
                },
            ),
        );

        let out1 = rt.step_tick(&mut world, 0.016, 0.0, &HashSet::new(), &HashSet::new());
        assert!(out1.logs.iter().any(|l| l.message == "v1:6"));

        // Modify disk file & reload_module -> v2 runs immediately!
        std::fs::write(
            &mod_file,
            r#"
            local M = {}
            function M.on_tick(ctx, dt)
                ctx.log("v2:reloaded")
            end
            return M
            "#,
        )
        .unwrap();
        rt.reload_module("behaviors/ticker").expect("reload");
        let out2 = rt.step_tick(&mut world, 0.016, 0.016, &HashSet::new(), &HashSet::new());
        assert!(out2.logs.iter().any(|l| l.message == "v2:reloaded"));

        // Verify hot-reloading a `require()`d helper module invalidates dependent callers!
        std::fs::write(
            &mod_file,
            r#"
            local helper = require("lib/helper")
            local M = {}
            function M.on_tick(ctx, dt)
                ctx.log("helper_val:" .. tostring(helper.mult(2)))
            end
            return M
            "#,
        )
        .unwrap();
        rt.reload_module("behaviors/ticker").expect("reload ticker");
        let out3 = rt.step_tick(&mut world, 0.016, 0.032, &HashSet::new(), &HashSet::new());
        assert!(out3.logs.iter().any(|l| l.message == "helper_val:6"));

        std::fs::write(
            tmp.join("lib/helper.luau"),
            "return { mult = function(x) return x * 10 end }\n",
        )
        .unwrap();
        rt.reload_module("lib/helper").expect("reload helper");
        let out4 = rt.step_tick(&mut world, 0.016, 0.048, &HashSet::new(), &HashSet::new());
        assert!(
            out4.logs.iter().any(|l| l.message == "helper_val:20"),
            "Dependent caller must pick up reloaded helper! logs={:?}",
            out4.logs
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn multi_entity_handle_isolation_fresh_sim_time_causal_on_end_and_wait_tag() {
        let mut rt = LuauRuntime::new("scripts").expect("LuauRuntime");
        rt.register_inline_module(
            "abilities/multi_test",
            r#"
            local A = {}
            function A.on_activate(ctx)
                local t0 = ctx.sim_time
                ctx.task.wait_tag_added(ctx.owner, "State.Ready")
                local t1 = ctx.sim_time
                ctx.gas.add_tag(ctx.owner, "State.PostActivate")
                ctx.log(string.format("resumed:%.2f->%.2f", t0, t1))
            end
            function A.on_end(ctx, cancelled)
                local saw_tag = ctx.gas.has_tag(ctx.owner, "State.PostActivate")
                ctx.log("end:" .. tostring(cancelled) .. ":saw_post=" .. tostring(saw_tag))
            end
            return A
            "#,
        );

        let mut world = test_world();
        let make_asc = || {
            let mut asc = AbilitySystemComp::combat_starter(100.0, 50.0, 10.0);
            asc.grant_ability(AbilityDef {
                id: "Ability.Multi".into(),
                script_module: Some("abilities/multi_test".into()),
                ability_tags: vec![GameplayTag::new("Ability.Test")],
                activation_blocked_tags: vec![GameplayTag::new("State.Debuff.Stun")],
                ..Default::default()
            });
            asc
        };
        let ent_a = world.spawn_blueprint(
            EntityBlueprint {
                name: "ActorA".into(),
                ..Default::default()
            }
            .with_comp("ability_system", &make_asc()),
        );
        let ent_b = world.spawn_blueprint(
            EntityBlueprint {
                name: "ActorB".into(),
                ..Default::default()
            }
            .with_comp("ability_system", &make_asc()),
        );

        // Both actors get handle=1 on their own ASC!
        let (h_a, _) = rt
            .try_activate_ability(&mut world, ent_a, "Ability.Multi", None, 1.0)
            .unwrap();
        let (h_b, _) = rt
            .try_activate_ability(&mut world, ent_b, "Ability.Multi", None, 1.0)
            .unwrap();
        assert_eq!(h_a, 1);
        assert_eq!(h_b, 1);
        assert_eq!(rt.running_task_count(), 2);

        // Cancel ActorA ONLY -> ActorB's coroutine (also handle=1!) MUST remain alive!
        let (cancelled_cnt, _) = rt.cancel_abilities_with_tags(
            &mut world,
            ent_a,
            &[GameplayTag::new("Ability.Test")],
            1.5,
        );
        assert_eq!(cancelled_cnt, 1);
        assert_eq!(rt.running_task_count(), 1);

        // Add State.Ready to ActorB at sim_time=2.50 -> ActorB resumes with fresh sim_time=2.50
        // and its on_end observes State.PostActivate set by on_activate!
        {
            let mut asc_b = world
                .ecs
                .get::<&mut AbilitySystemComp>(world.hecs_entity(ent_b).unwrap())
                .unwrap();
            asc_b.add_loose_tag(&GameplayTag::new("State.Ready"));
        }
        let out = rt.step_tick(&mut world, 0.25, 2.50, &HashSet::new(), &HashSet::new());
        assert_eq!(rt.running_task_count(), 0);
        assert!(
            out.logs.iter().any(|l| l.message == "resumed:1.00->2.50"),
            "Expected fresh sim_time across coroutine yield, logs={:?}",
            out.logs
        );
        assert!(
            out.logs.iter().any(|l| l.message == "end:false:saw_post=true"),
            "Expected on_end to observe on_activate commands causally, logs={:?}",
            out.logs
        );
    }

    #[test]
    fn luau_ctx_audio_api_emits_wwise_and_bus_actions_and_reads_telemetry() {
        let mut rt = LuauRuntime::new("scripts").expect("LuauRuntime");
        let mut peaks = std::collections::HashMap::new();
        peaks.insert("master".to_string(), -6.5);
        rt.set_audio_telemetry("Wwise Native SDK (C-ABI)", peaks);
        rt.register_inline_module(
            "behaviors/audio_tester",
            r#"
            local M = {}
            function M.on_init(ctx)
                ctx.audio.set_switch("Surface", "Ice", ctx.owner)
                ctx.audio.set_rtpc("FireIntensity", 0.85, ctx.owner)
                ctx.audio.set_state("Environment", "Cathedral")
                ctx.audio.post_event("Play_Footstep", ctx.owner, { 1.0, 0.0, -2.0 })
                ctx.audio.set_bus("SFX", { volume_db = -3.0, mute = false })
                ctx.log("backend=" .. ctx.audio.backend_kind() .. "|peak=" .. string.format("%.1f", ctx.audio.get_bus_peak_db("Master")))
            end
            return M
            "#,
        );
        let mut world = test_world();
        world.spawn_blueprint(
            EntityBlueprint {
                name: "AudioHero".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "behaviors/audio_tester".into(),
                    enabled: true,
                    params: BTreeMap::new(),
                },
            ),
        );
        let out = rt.step_tick(&mut world, 1.0 / 60.0, 0.0, &HashSet::new(), &HashSet::new());
        assert!(
            out.logs
                .iter()
                .any(|l| l.message == "backend=Wwise Native SDK (C-ABI)|peak=-6.5"),
            "Unexpected logs: {:?}",
            out.logs
        );
        assert_eq!(out.audio_actions.len(), 5);

        // Verify suspended ability coroutines (resume_ready_tasks) & on_end preserve audio telemetry!
        rt.register_inline_module(
            "abilities/audio_coro",
            r#"
            local A = {}
            function A.on_activate(ctx)
                ctx.task.wait_delay(0.05)
                ctx.log("coro_resume:" .. ctx.audio.backend_kind() .. "|" .. string.format("%.1f", ctx.audio.get_bus_peak_db("Master")))
            end
            function A.on_end(ctx, cancelled)
                ctx.log("coro_end:" .. ctx.audio.backend_kind() .. "|" .. string.format("%.1f", ctx.audio.get_bus_peak_db("Master")))
            end
            return A
            "#,
        );
        let mut asc = AbilitySystemComp::combat_starter(100.0, 50.0, 10.0);
        asc.grant_ability(AbilityDef {
            id: "Ability.AudioCoro".into(),
            script_module: Some("abilities/audio_coro".into()),
            ..Default::default()
        });
        let caster = world.spawn_blueprint(
            EntityBlueprint {
                name: "AudioCaster".into(),
                ..Default::default()
            }
            .with_comp("ability_system", &asc),
        );
        rt.try_activate_ability(&mut world, caster, "Ability.AudioCoro", None, 0.0)
            .unwrap();
        let out2 = rt.step_tick(&mut world, 0.10, 0.10, &HashSet::new(), &HashSet::new());
        assert!(
            out2.logs
                .iter()
                .any(|l| l.message == "coro_resume:Wwise Native SDK (C-ABI)|-6.5"),
            "Coroutine resume lost audio telemetry: {:?}",
            out2.logs
        );
        assert!(
            out2.logs
                .iter()
                .any(|l| l.message == "coro_end:Wwise Native SDK (C-ABI)|-6.5"),
            "Coroutine on_end lost audio telemetry: {:?}",
            out2.logs
        );
    }

    #[test]
    fn phase2_godot_lifecycle_autoloads_timers_bus_ui_storage_and_numeric_audio_id() {
        use engine_ui::{UiAnchor, UiCanvasComp, UiNode};
        use engine_vfs::DirVfs;
        use std::sync::Arc;

        let tmp = std::env::temp_dir().join("splax_phase2_sdk_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("data")).unwrap();
        std::fs::write(tmp.join("data/items.json"), r#"{"potion":{"heal":35}}"#).unwrap();

        let vfs: Arc<dyn engine_vfs::Vfs> = Arc::new(DirVfs::new(tmp.clone(), tmp.join("user")));
        let mut rt = LuauRuntime::new(tmp.join("scripts")).expect("LuauRuntime");
        rt.set_vfs(Some(vfs), "scripts");
        rt.set_autoload_modules(&["autoloads/game_mgr".to_string()]);

        rt.register_inline_module(
            "autoloads/game_mgr",
            r#"
            local M = {}
            function M.on_ready(ctx, self)
                self.transitions = 0
                ctx.game_state.score = 100
                ctx.bus.on("score.add", function(payload, c)
                    c.game_state.score = (c.game_state.score or 0) + (payload.amount or 0)
                end)
                ctx.log("autoload_ready")
            end
            function M.on_scene_changing(ctx, self, next_uri)
                self.transitions = (self.transitions or 0) + 1
                ctx.log("scene_changing:" .. tostring(next_uri))
            end
            function M.on_scene_loaded(ctx, self, uri)
                ctx.log("scene_loaded:" .. tostring(uri) .. "|score=" .. tostring(ctx.game_state.score) .. "|t=" .. tostring(self.transitions))
            end
            return M
            "#,
        );
        rt.register_inline_module(
            "behaviors/hero_stub",
            r#"
            local M = {}
            function M.on_enter_tree(ctx, self)
                self.stage = "entered"
            end
            function M.on_ready(ctx, self)
                self.stage = self.stage .. "+ready"
                local items = ctx.data.load_json("res://data/items.json")
                local heal = items and items.potion and items.potion.heal or 0
                ctx.storage.save_json("slot1.json", { hp = 80 + heal })
                local loaded = ctx.storage.load_json("slot1.json")
                ctx.ui.set_text("score_lbl", "HP:" .. tostring(loaded.hp))
                ctx.ui.set_progress("hp_bar", 0.65)
                local pid = ctx.audio.post_event("Play_HeroReady", ctx.owner)
                assert(type(pid) == "number" and pid >= 1, "post_event must return numeric PlayingId")
                ctx.bus.emit("score.add", { amount = 50 })
                ctx.timer.after(0.05, function(c)
                    c.log("timer_fired:" .. tostring(c.game_state.score))
                end)
                ctx.log("hero_ready:" .. self.stage .. "|pid=" .. tostring(pid))
            end
            function M.on_physics_tick(ctx, self, dt)
                self.ticks = (self.ticks or 0) + 1
            end
            function M.on_input(ctx, self, ev)
                ctx.log("input:" .. ev.kind .. ":" .. ev.key)
                return true
            end
            function M.on_exit_tree(ctx, self)
                ctx.log("hero_exit:" .. tostring(self.ticks))
            end
            return M
            "#,
        );

        let mut world = test_world();
        let mut canvas = UiCanvasComp::default();
        canvas
            .root
            .children
            .push(UiNode::label("score_lbl", "INIT", UiAnchor::TopLeft, [8.0, 8.0]));
        canvas.root.children.push(UiNode::progress_bar(
            "hp_bar",
            UiAnchor::TopLeft,
            [8.0, 32.0],
            [120.0, 14.0],
            1.0,
            [60, 220, 120, 255],
        ));
        let canvas_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "Hud".into(),
                ..Default::default()
            }
            .with_comp("ui_canvas", &canvas),
        );
        world.spawn_blueprint(
            EntityBlueprint {
                name: "Hero".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "behaviors/hero_stub".into(),
                    enabled: true,
                    params: BTreeMap::new(),
                },
            ),
        );

        let mut just_p = HashSet::new();
        just_p.insert("e".to_string());
        let out1 = rt.step_tick(&mut world, 0.03, 0.03, &just_p, &just_p);
        assert!(out1.logs.iter().any(|l| l.message == "autoload_ready"));
        assert!(out1.logs.iter().any(|l| l.message == "hero_ready:entered+ready|pid=1"));
        assert!(out1.logs.iter().any(|l| l.message == "input:key_down:e"));
        assert!(out1.ui_changed);
        let ce = world.hecs_entity(canvas_id).unwrap();
        let uc = world.ecs.get::<&UiCanvasComp>(ce).unwrap();
        assert_eq!(uc.find("score_lbl").unwrap().text, "HP:115");
        assert!((uc.find("hp_bar").unwrap().value - 0.65).abs() < 1e-4);
        drop(uc);

        let out2 = rt.step_tick(&mut world, 0.06, 0.09, &HashSet::new(), &HashSet::new());
        assert!(out2.logs.iter().any(|l| l.message == "timer_fired:150"));

        let out_ch = rt.notify_scene_changing(&mut world, "res://scenes/level2.ron", 0.07);
        assert!(out_ch.logs.iter().any(|l| l.message == "scene_changing:res://scenes/level2.ron"));
        let out_exit = rt.notify_play_stop(&mut world, 0.07);
        assert!(out_exit.logs.iter().any(|l| l.message.starts_with("hero_exit:")));
        rt.reset_for_scene_transition();
        let out_ld = rt.notify_scene_loaded(&mut world, "res://scenes/level2.ron", 0.07);
        assert!(
            out_ld
                .logs
                .iter()
                .any(|l| l.message == "scene_loaded:res://scenes/level2.ron|score=150|t=1"),
            "Autoload & game_state must survive scene transition! logs={:?}",
            out_ld.logs
        );

        let d_luau = generate_luau_type_stubs();
        assert!(d_luau.contains("export type EntityBehavior"));
        assert!(d_luau.contains("export type AutoloadSingleton"));
        assert!(d_luau.contains("world_to_screen"));
        let luaurc = generate_luaurc_json("scripts", &BTreeMap::new());
        assert!(luaurc.contains("splax"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn late_frame_third_person_orbit_script_sphere_cast_and_external_camera_pose() {
        let script_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../scripts/camera/third_person_orbit.luau");
        let source = std::fs::read_to_string(&script_path)
            .expect("scripts/camera/third_person_orbit.luau must exist");

        // 1. Validate every ctx.* symbol against splax.d.luau stubs (0 unknown symbols!)
        let diags = validate_script_sdk_symbols(&source);
        assert!(
            diags.is_empty(),
            "third_person_orbit.luau must have zero unknown SDK symbols: {diags:?}"
        );

        // 2. Execute on_frame + on_late_frame with injected SpatialQueryProvider
        struct WallSpatialProvider {
            wall_id: engine_ecs::components::EntityId,
            wall_dist: f32,
        }
        impl SpatialQueryProvider for WallSpatialProvider {
            fn raycast(
                &self,
                origin: [f32; 3],
                dir: [f32; 3],
                max_dist: f32,
                filter: &SpatialCastFilter,
            ) -> Option<SpatialCastHit> {
                self.sphere_cast(origin, dir, max_dist, 0.0, filter)
            }
            fn sphere_cast(
                &self,
                origin: [f32; 3],
                dir: [f32; 3],
                max_dist: f32,
                _radius: f32,
                filter: &SpatialCastFilter,
            ) -> Option<SpatialCastHit> {
                if filter.ignore_subtrees.is_empty()
                    || !filter.ignore_tags.iter().any(|t| t == "camera_ignore")
                {
                    return None;
                }
                if self.wall_dist <= max_dist {
                    Some(SpatialCastHit {
                        entity: Some(self.wall_id),
                        pos: [
                            origin[0] + dir[0] * self.wall_dist,
                            origin[1] + dir[1] * self.wall_dist,
                            origin[2] + dir[2] * self.wall_dist,
                        ],
                        normal: [-dir[0], -dir[1], -dir[2]],
                        distance: self.wall_dist,
                    })
                } else {
                    None
                }
            }
        }

        let mut world = test_world();
        let player_id = world.spawn_blueprint(EntityBlueprint {
            name: "Player".into(),
            tags: vec!["player".into()],
            transform: Transform {
                pos: [2.0, 0.0, -3.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let wall_id = world.spawn_blueprint(EntityBlueprint {
            name: "Wall".into(),
            transform: Transform {
                pos: [2.0, 1.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let mut params = BTreeMap::new();
        params.insert("target_entity".into(), ScriptValue::Number(player_id.0 as f64));
        params.insert("distance".into(), ScriptValue::Number(6.5));
        params.insert("debug_draw".into(), ScriptValue::Bool(true));
        let cam_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "ThirdPersonCam".into(),
                transform: Transform {
                    pos: [2.0, 3.0, 3.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "camera/third_person_orbit.luau".into(),
                    enabled: true,
                    params,
                },
            ),
        );
        world.rebuild_children_and_transforms();

        let mut rt = LuauRuntime::new("scripts").expect("LuauRuntime::new");
        rt.register_inline_module("camera/third_person_orbit", source);
        let wall_for_factory = wall_id;
        rt.set_spatial_query_factory(Some(std::sync::Arc::new(move |_| {
            std::sync::Arc::new(WallSpatialProvider {
                wall_id: wall_for_factory,
                wall_dist: 2.4,
            })
        })));

        let mut snap = ScriptRuntimeSnapshot::default();
        snap.cursor_locked = true;
        snap.mouse_delta = [40.0, 10.0];
        snap.mouse_wheel = 1.0;
        rt.set_runtime_snapshot(snap);

        let empty = HashSet::new();
        let frame_out = rt.step_frame(&mut world, 1.0 / 60.0, 0.016, &empty, &empty);
        assert!(
            frame_out.logs.iter().all(|l| l.level != ScriptLogLevel::Error),
            "on_frame must have zero errors: {:?}",
            frame_out.logs
        );
        let basis_yaw = frame_out.camera_actions.iter().find_map(|a| match a {
            ScriptCameraAction::SetMoveBasisYaw { yaw_deg } => *yaw_deg,
            _ => None,
        });
        assert!(
            basis_yaw.is_some(),
            "on_frame must publish SetMoveBasisYaw for 0-frame-lag KCC movement"
        );

        let late_out = rt.step_late_frame(&mut world, 1.0 / 60.0, 0.016, &empty, &empty);
        assert!(
            late_out.logs.iter().all(|l| l.level != ScriptLogLevel::Error),
            "on_late_frame must have zero errors: {:?}",
            late_out.logs
        );
        let vpose = late_out.camera_actions.iter().find_map(|a| match a {
            ScriptCameraAction::SetVirtualPose {
                entity,
                eye,
                target,
                fov_y_deg,
                ..
            } if *entity == cam_id => Some((*eye, *target, *fov_y_deg)),
            _ => None,
        });
        let (eye, target, fov) = vpose.expect("on_late_frame must emit SetVirtualPose");
        let dist = glam::Vec3::from(eye).distance(glam::Vec3::from(target));
        assert!(
            dist < 5.5,
            "logic-layer SpringArm via sphere_cast must pull camera inside wall hit, got dist={dist}"
        );
        assert!(fov.unwrap_or(0.0) >= 20.0);

        assert!(
            late_out.debug_actions.iter().any(|d| matches!(
                d,
                ScriptDebugAction::Draw {
                    category: engine_debug::DebugDrawCategory::Camera,
                    ..
                }
            )),
            "debug_draw=true must emit DebugDrawCategory::Camera primitives"
        );
    }

    #[cfg(feature = "mlua-native")]
    #[test]
    fn req07_on_ready_before_on_frame_self_delete_probe_quota_and_cursor_capture() {
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::Arc;
        use crate::snapshot::{SpringArmProbeProvider, MAX_SPRING_ARM_PROBES_PER_FRAME};

        struct MockProbe {
            calls: Arc<AtomicU32>,
        }
        impl SpringArmProbeProvider for MockProbe {
            fn probe_spring_arm(
                &self,
                _origin: [f32; 3],
                _dir: [f32; 3],
                _max_dist: f32,
                _radius: f32,
                _collision_mask: u32,
                _ignore_entities: &[u64],
            ) -> Option<f32> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                Some(2.25)
            }
        }

        let mut rt = LuauRuntime::new("scripts").expect("LuauRuntime");
        rt.register_inline_module(
            "behaviors/self_del_probe",
            r#"
            local M = {}
            function M.on_ready(ctx, self)
                ctx.log("ready:" .. tostring(ctx.owner))
                if ctx.params.suicide == true then
                    ctx.world.despawn(ctx.owner)
                end
            end
            function M.on_frame(ctx, self, dt)
                ctx.log("frame:" .. tostring(ctx.owner))
                local hits = 0
                local seventeenth = -1
                for i = 1, 17 do
                    local d = ctx.world.probe_spring_arm({0,1,0}, {0,0,1}, 5.0, 0.2, { collision_mask = 1 })
                    if d ~= nil then
                        hits += 1
                    elseif i == 17 then
                        seventeenth = 0
                    end
                end
                ctx.log("probes:" .. tostring(hits) .. ":17th=" .. tostring(seventeenth))
                if ctx.input.was_cursor_capture_clicked() then
                    ctx.input.set_cursor_locked(true)
                    ctx.input.arm_cursor_capture_on_next_click(false)
                end
            end
            return M
            "#,
        );
        let calls = Arc::new(AtomicU32::new(0));
        rt.set_spring_arm_probe_provider(Some(Arc::new(MockProbe {
            calls: calls.clone(),
        })));

        let mut world = test_world();
        let mut suicide_params = BTreeMap::new();
        suicide_params.insert("suicide".into(), ScriptValue::Bool(true));
        let e_suicide = world.spawn_blueprint(
            EntityBlueprint {
                name: "Suicide".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "behaviors/self_del_probe".into(),
                    enabled: true,
                    params: suicide_params,
                },
            ),
        );
        let e_survivor = world.spawn_blueprint(
            EntityBlueprint {
                name: "Survivor".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "behaviors/self_del_probe".into(),
                    enabled: true,
                    params: BTreeMap::new(),
                },
            ),
        );

        let out_f1 = rt.step_frame(&mut world, 1.0 / 120.0, 0.01, &HashSet::new(), &HashSet::new());
        assert!(out_f1.logs.iter().any(|l| l.message == format!("ready:{}", e_suicide.0)));
        assert!(!out_f1.logs.iter().any(|l| l.message == format!("frame:{}", e_suicide.0)));
        assert!(world.hecs_entity(e_suicide).is_none());
        let r_idx = out_f1
            .logs
            .iter()
            .position(|l| l.message == format!("ready:{}", e_survivor.0))
            .expect("survivor on_ready");
        let f_idx = out_f1
            .logs
            .iter()
            .position(|l| l.message == format!("frame:{}", e_survivor.0))
            .expect("survivor on_frame");
        assert!(r_idx < f_idx, "on_ready must execute before first on_frame");
        assert!(out_f1.logs.iter().any(|l| l.message == "probes:16:17th=0"));
        assert_eq!(calls.load(Ordering::Relaxed), MAX_SPRING_ARM_PROBES_PER_FRAME);

        let mut snap = ScriptRuntimeSnapshot::default();
        snap.cursor_capture_clicked = true;
        rt.set_runtime_snapshot(snap);
        let out_f2 = rt.step_frame(&mut world, 1.0 / 120.0, 0.02, &HashSet::new(), &HashSet::new());
        assert!(out_f2.logs.iter().any(|l| l.message == "probes:16:17th=0"));
        assert_eq!(calls.load(Ordering::Relaxed), MAX_SPRING_ARM_PROBES_PER_FRAME * 2);
        assert_eq!(out_f2.cursor_locked, Some(true));
        assert_eq!(out_f2.cursor_relock_on_next_click, Some(false));
    }

    #[test]
    fn req04_procedural_pose_batch_limits_nan_and_deferred_visibility() {
        let mut rt = LuauRuntime::new("scripts").expect("LuauRuntime::new");
        rt.register_inline_module(
            "behaviors/proc_rig",
            r#"
            local M = {}
            function M.on_tick(ctx, self, dt)
                local bones = ctx.anim.list_bones(ctx.owner)
                ctx.log("bone_count:" .. tostring(#bones))
                local tf0 = ctx.anim.get_bone_transform(ctx.owner, "Arm")
                if tf0 ~= nil then
                    ctx.log(string.format("arm_y_before:%.2f", tf0.pos.y))
                end

                -- 1) 256-entry batch succeeds
                local ok256 = {}
                for i = 1, 255 do
                    ok256["Ghost_" .. tostring(i)] = { rot_deg = {0, 0, 0} }
                end
                ok256["Arm"] = { rot_deg = {0, 0, 90}, mode = "replace", weight = 1.0 }
                local r256 = ctx.anim.set_pose_batch(ctx.owner, ok256)
                ctx.log("batch256:" .. tostring(r256))

                -- Deferred visibility: mid-tick read still sees pre-flush snapshot
                local tf_mid = ctx.anim.get_bone_transform(ctx.owner, "Arm")
                if tf_mid ~= nil then
                    ctx.log(string.format("arm_y_mid:%.2f", tf_mid.pos.y))
                end

                -- 2) 257-entry batch must be rejected atomically (zero partial writes)
                local bad257 = {}
                bad257["Arm"] = { rot_deg = {0, 0, -45} }
                for i = 1, 256 do
                    bad257["Extra_" .. tostring(i)] = { rot_deg = {0, 0, 0} }
                end
                local r257 = ctx.anim.set_pose_batch(ctx.owner, bad257)
                ctx.log("batch257:" .. tostring(r257))

                -- 3) NaN entry must be rejected atomically (zero partial writes)
                local bad_nan = {
                    Root = { pos = {0, 5, 0} },
                    Arm = { rot_deg = {0/0, 0, 0} },
                }
                local r_nan = ctx.anim.set_pose_batch(ctx.owner, bad_nan)
                ctx.log("batch_nan:" .. tostring(r_nan))

                -- 4) Squash & quantize_fps on procedural-only SkeletonComp (no AnimPlayerComp)
                ctx.anim.set_quantize_fps(24, ctx.owner)
                ctx.anim.squash_stretch(0.8, 0.25, ctx.owner)
            end
            return M
            "#,
        );

        let mut world = test_world();
        let skel = engine_anim::SkeletonComp {
            rig: engine_anim::SkeletonRig {
                name: "TwoBone".into(),
                bones: vec![
                    engine_anim::BoneDef {
                        name: "Root".into(),
                        parent: None,
                        rest_pos: [0.0, 0.0, 0.0],
                        rest_rot_deg: [0.0, 0.0, 0.0],
                        rest_scale: [1.0, 1.0, 1.0],
                        bound_entity_name: None,
                        spring: None,
                    },
                    engine_anim::BoneDef {
                        name: "Arm".into(),
                        parent: Some(0),
                        rest_pos: [0.0, 1.0, 0.0],
                        rest_rot_deg: [0.0, 0.0, 0.0],
                        rest_scale: [1.0, 1.0, 1.0],
                        bound_entity_name: None,
                        spring: None,
                    },
                ],
                sockets: Vec::new(),
                weight_zones: Vec::new(),
            },
            skinned: true,
            skin_mode: engine_anim::SkinMode::Dqs,
            ..Default::default()
        };
        let rig_ent = world.spawn_blueprint(
            EntityBlueprint {
                name: "ProcRig".into(),
                ..Default::default()
            }
            .with_comp("skeleton", &skel)
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "behaviors/proc_rig".into(),
                    enabled: true,
                    params: BTreeMap::new(),
                },
            ),
        );

        let out = rt.step_tick(&mut world, 1.0 / 60.0, 0.016, &HashSet::new(), &HashSet::new());
        assert!(out.logs.iter().any(|l| l.message == "bone_count:2"));
        assert!(out.logs.iter().any(|l| l.message == "arm_y_before:1.00"));
        assert!(out.logs.iter().any(|l| l.message == "arm_y_mid:1.00"));
        assert!(out.logs.iter().any(|l| l.message == "batch256:true"));
        assert!(out.logs.iter().any(|l| l.message == "batch257:false"));
        assert!(out.logs.iter().any(|l| l.message == "batch_nan:false"));

        let sk = world.get_comp::<engine_anim::SkeletonComp>(rig_ent).unwrap();
        assert!(sk.pose_dirty, "batch256 must mark skeleton pose_dirty");
        assert_eq!(sk.quantize_fps, Some(24.0));
        assert!(sk.squash.is_some(), "squash_stretch must attach to SkeletonComp without AnimPlayerComp");
        assert!(sk.pose_overrides[0].is_none(), "atomic NaN rejection must NOT write Root override");
        let arm_ov = sk.pose_overrides[1].expect("Arm override from batch256 must survive rejected batch257");
        let (_y, _p, roll) = arm_ov.rot.unwrap().to_euler(glam::EulerRot::YXZ);
        assert!(
            (roll.to_degrees() - 90.0).abs() < 0.1,
            "Arm override must remain +90 deg from batch256 (not overwritten by batch257), got {}",
            roll.to_degrees()
        );
    }

    #[test]
    fn req04_contact_lua_surface_priority_preview_and_snapshot_serde() {
        // 1. ScriptRuntimeSnapshot must serialize/deserialize cleanly with zero Arcs
        let mut snap = ScriptRuntimeSnapshot::default();
        snap.contact_matrix_version = 7;
        let json = serde_json::to_string(&snap).expect("snapshot serde_json");
        let back: ScriptRuntimeSnapshot = serde_json::from_str(&json).expect("snapshot deser");
        assert_eq!(back.contact_matrix_version, 7);

        // 2. Build ContactMatrixRegistry with custom overlay + suppression rule
        let mut reg = engine_contact::ContactMatrixRegistry::new_with_defaults();
        let mut asset = engine_contact::ContactMatrixAsset::default();
        asset.surface_parents.insert("powder_snow".into(), "snow".into());
        asset.rules.push(engine_contact::ContactRule {
            surface_a: "*".into(),
            surface_b: "powder_snow".into(),
            kind: engine_contact::ContactKind::Land,
            suppress: true,
            ..Default::default()
        });
        reg.mount_layer("project", engine_contact::PRIORITY_PROJECT, false, asset);

        let mut rt = LuauRuntime::new("scripts").expect("LuauRuntime::new");
        rt.set_contact_registry(Some(std::sync::Arc::new(reg)));
        rt.register_inline_module(
            "behaviors/contact_probe",
            r#"
            local M = {}
            function M.on_tick(ctx, self, dt)
                local s_comp = ctx.contact.resolve_surface({0,0,0}, ctx.params.ent_surface)
                local s_pix = ctx.contact.resolve_surface({0,0,0}, ctx.params.ent_pixel)
                local s_met = ctx.contact.resolve_surface({0,0,0}, ctx.params.ent_metal)
                local s_def = ctx.contact.resolve_surface({50,0,50})
                ctx.log("surf:" .. s_comp .. "," .. s_pix .. "," .. s_met .. "," .. s_def)

                local p_slash = ctx.contact.preview({
                    pos = {0,0,0},
                    surface_a = "metal",
                    surface_b = "stone",
                    kind = "slash",
                    impulse = 6.0,
                })
                ctx.log("slash_vfx:" .. tostring(p_slash and p_slash.vfx_recipe or "nil"))

                local p_sup = ctx.contact.preview({
                    pos = {0,0,0},
                    surface_a = "boot",
                    surface_b = "powder_snow",
                    kind = "land",
                    impulse = 5.0,
                })
                ctx.log("suppressed:" .. tostring(p_sup == nil))

                ctx.contact.set_surface_parent("runtime", "deep_powder", "powder_snow")
                ctx.contact.set_rule("runtime", {
                    surface_a = "*",
                    surface_b = "deep_powder",
                    kind = "footstep",
                    vfx_recipe = "snow_puff",
                })
                ctx.contact.emit({
                    pos = {1,2,3},
                    surface_a = "boot",
                    surface_b = "deep_powder",
                    kind = "footstep",
                    impulse = 3.0,
                })
            end
            return M
            "#,
        );

        let mut world = test_world();
        let ent_surface = world.spawn_blueprint(
            EntityBlueprint {
                name: "SurfComp".into(),
                ..Default::default()
            }
            .with_comp(
                "surface_material",
                &engine_contact::SurfaceMaterialComp {
                    material: "Wood".into(),
                },
            )
            .with_comp(
                "material",
                &engine_splat::PixelMaterialComp {
                    metallic: 0.95,
                    ..Default::default()
                },
            ),
        );
        let ent_pixel = world.spawn_blueprint(
            EntityBlueprint {
                name: "PixelSurf".into(),
                ..Default::default()
            }
            .with_comp(
                "material",
                &engine_splat::PixelMaterialComp {
                    surface_material: Some("Snow".into()),
                    metallic: 0.9,
                    ..Default::default()
                },
            ),
        );
        let ent_metal = world.spawn_blueprint(
            EntityBlueprint {
                name: "MetalOnly".into(),
                ..Default::default()
            }
            .with_comp(
                "material",
                &engine_splat::PixelMaterialComp {
                    metallic: 0.80,
                    ..Default::default()
                },
            ),
        );

        let mut params = BTreeMap::new();
        params.insert("ent_surface".into(), ScriptValue::Number(ent_surface.0 as f64));
        params.insert("ent_pixel".into(), ScriptValue::Number(ent_pixel.0 as f64));
        params.insert("ent_metal".into(), ScriptValue::Number(ent_metal.0 as f64));
        world.spawn_blueprint(
            EntityBlueprint {
                name: "Probe".into(),
                ..Default::default()
            }
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "behaviors/contact_probe".into(),
                    enabled: true,
                    params,
                },
            ),
        );

        let out = rt.step_tick(&mut world, 1.0 / 60.0, 0.016, &HashSet::new(), &HashSet::new());
        assert!(
            out.logs.iter().any(|l| l.message == "surf:wood,snow,metal,stone"),
            "unexpected logs: {:?}",
            out.logs
        );
        assert!(out.logs.iter().any(|l| l.message == "slash_vfx:metal_sparks"));
        assert!(out.logs.iter().any(|l| l.message == "suppressed:true"));
        assert_eq!(out.contact_actions.len(), 3, "FIFO set_surface_parent -> set_rule -> emit");
        assert!(matches!(
            out.contact_actions[0],
            ScriptContactAction::SetSurfaceParent { .. }
        ));
        assert!(matches!(
            out.contact_actions[1],
            ScriptContactAction::SetRule { .. }
        ));
        assert!(matches!(
            out.contact_actions[2],
            ScriptContactAction::Emit { .. }
        ));
    }
}
