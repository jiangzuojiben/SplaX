use crate::host::EngineHost;
use engine_command::command::{CommandSource, EngineCommand, EngineQuery};
use engine_ecs::components::GlobalTransform;
use engine_gas::AbilitySystemComp;
use engine_gpu::context::GpuContext;
use engine_samples::builtin_world_by_name;
use engine_scene::scene_doc::SceneDoc;
use engine_script::{LuauRuntime, ScriptLogLevel};
use std::path::PathBuf;

fn workspace_scripts_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("scripts")
}

#[test]
fn living_world_three_elemental_luau_scripts_pass_syntax_check() {
    let scripts_root = workspace_scripts_root();
    let rt = LuauRuntime::new(&scripts_root).expect("LuauRuntime init");
    for rel in [
        "abilities/fireball_blast.luau",
        "abilities/frost_nova.luau",
        "abilities/chain_lightning.luau",
    ] {
        let path = scripts_root.join(rel);
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("Failed to read {}: {e}", path.display()));
        rt.check_syntax(&src, rel)
            .unwrap_or_else(|e| panic!("Luau syntax error in {rel}: {e}"));
    }
}

#[test]
fn living_world_showcase_all_three_abilities_collapse_and_rollback() {
    // 1. Verify `builtin_world_by_name("living_world")` loads & RON-roundtrips cleanly
    let preset_world = builtin_world_by_name("living_world").expect("living_world preset");
    let doc = SceneDoc::from_world(&preset_world);
    let tmp_ron = std::env::temp_dir().join(format!(
        "codeclaw_living_world_roundtrip_{}.ron",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp_ron);
    doc.save_ron(&tmp_ron).expect("RON serialize living_world");
    let roundtripped = SceneDoc::load_from_path(&tmp_ron).expect("RON parse living_world");
    let _ = std::fs::remove_file(&tmp_ron);
    assert_eq!(roundtripped.entities.len(), doc.entities.len());

    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        200,
        None,
    );
    host.install_test_samples();
    host.scripts = LuauRuntime::new(workspace_scripts_root()).expect("LuauRuntime scripts dir");
    let scripts_root = workspace_scripts_root();
    host.scripts = LuauRuntime::new(&scripts_root).expect("workspace scripts root");
    host.scripts.register_cue_handler_module("cues/combat_cues");

    let query_voxels = |host: &mut EngineHost, eid| -> u64 {
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.query",
            serde_json::to_value(EngineQuery::DestructInspect { entity: eid }).unwrap(),
        )
        .unwrap()["current_solid_count"]
            .as_u64()
            .unwrap()
    };
    let query_chem = |host: &mut EngineHost| -> serde_json::Value {
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.query",
            serde_json::to_value(EngineQuery::ChemistryInspect { entity: None }).unwrap(),
        )
        .unwrap()
    };

    // Load `living_world` preset into EngineHost
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::LoadPreset {
            name: "living_world".into(),
        },
        None,
    )
    .expect("load living_world preset");
    let _ = query_chem(&mut host);

    let edit_entity_count = host.state.world.entity_count();
    let entities = host.state.world.list_entities(None);

    let hero_id = entities
        .iter()
        .find(|e| e.name == "Elementalist")
        .expect("Elementalist hero")
        .id;
    let slime_id = entities
        .iter()
        .find(|e| e.name == "RiverTargetSlime")
        .expect("RiverTargetSlime")
        .id;
    let bridge_id = entities
        .iter()
        .find(|e| e.name.contains("Bridge"))
        .expect("WoodenBridge entity")
        .id;
    let tower_id = entities
        .iter()
        .find(|e| e.name.contains("Watchtower"))
        .expect("Watchtower entity")
        .id;

    let bridge_edit_voxels = query_voxels(&mut host, bridge_id);
    let tower_edit_voxels = query_voxels(&mut host, tower_id);
    assert!(bridge_edit_voxels > 40 && tower_edit_voxels > 100);

    let tower_pos = host
        .state
        .world
        .ecs
        .get::<&GlobalTransform>(host.state.world.hecs_entity(tower_id).unwrap())
        .unwrap()
        .0
        .w_axis
        .truncate();

    // 2. Enter Play mode -> activates GpuChemistrySurface & MPM solver with 0 NaNs
    host.enter_play();
    host.step_sim(4, Some(1.0 / 60.0));
    let chem_initial = query_chem(&mut host);

    assert!(
        host.chemistry_surface.is_active(),
        "GpuChemistrySurface must activate in Play mode"
    );
    assert!(
        host.chemistry_surface.dispatch_count() > 0,
        "chemistry_surface.wgsl must dispatch in Play mode"
    );
    assert!(
        host.mpm.particle_count() > 200,
        "UpstreamWaterDrop + RiverTargetSlime must activate GPU MPM solver (p={})",
        host.mpm.particle_count()
    );
    let mpm_stats0 = host.mpm.readback_stats(&gpu.device, &gpu.queue);
    assert_eq!(mpm_stats0.nan_count, 0, "0 NaNs after Play startup");

    assert!(
        chem_initial["wet_cells"].as_u64().unwrap_or(0) > 0,
        "Living valley river must seed wet_cells: {chem_initial}"
    );
    let frozen_before_frost = chem_initial["frozen_cells"].as_u64().unwrap_or(0);
    let charged_before_lightning = chem_initial["charged_cells"].as_u64().unwrap_or(0);

    // 3. Activate `GA.FireballBlast` targeting the WoodenBridge -> ignites fire, blasts voxels & spawns debris
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::GasActivateAbility {
            entity: hero_id,
            ability_id: "GA.FireballBlast".into(),
            target: Some(bridge_id),
        },
        None,
    )
    .expect("activate GA.FireballBlast");
    host.step_sim(8, Some(1.0 / 60.0));
    let chem_after_fire = query_chem(&mut host);

    let burn_cells = chem_after_fire["active_burn_cells"].as_u64().unwrap_or(0);
    let max_temp = chem_after_fire["max_temp_c"].as_f64().unwrap_or(0.0);
    assert!(
        burn_cells > 0 || max_temp > 120.0,
        "GA.FireballBlast must ignite fire chemistry: {chem_after_fire}"
    );
    let bridge_after_fire = query_voxels(&mut host, bridge_id);
    assert!(
        bridge_after_fire < bridge_edit_voxels,
        "GA.FireballBlast must blast/burn WoodenBridge voxels: before={bridge_edit_voxels}, after={bridge_after_fire}"
    );
    let entities_after_fire = host.play_world.as_ref().unwrap().entity_count();
    assert!(
        entities_after_fire > edit_entity_count || host.mpm.rigid_body_count() > 0,
        "GA.FireballBlast must trigger voxel debris / VFX entities (edit={edit_entity_count}, play={entities_after_fire}, rb={})",
        host.mpm.rigid_body_count()
    );

    // 4. Activate `GA.ChainLightning` while `RiverTargetSlime` stands in the liquid wet river
    //    -> increases `charged_cells` & deals 2x wet-conductive shock damage (-36)!
    let slime_hp_before_lightning = host
        .play_world
        .as_ref()
        .unwrap()
        .ecs
        .get::<&AbilitySystemComp>(
            host.play_world.as_ref().unwrap().hecs_entity(slime_id).unwrap(),
        )
        .unwrap()
        .attributes
        .get_current("Health")
        .unwrap();

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::GasActivateAbility {
            entity: hero_id,
            ability_id: "GA.ChainLightning".into(),
            target: Some(slime_id),
        },
        None,
    )
    .expect("activate GA.ChainLightning");
    host.step_sim(4, Some(1.0 / 60.0));
    let chem_after_lightning = query_chem(&mut host);

    let charged_after_lightning = chem_after_lightning["charged_cells"].as_u64().unwrap_or(0);
    assert!(
        charged_after_lightning > charged_before_lightning,
        "GA.ChainLightning must electrify river cells: before={charged_before_lightning}, after={charged_after_lightning} ({chem_after_lightning})"
    );

    let slime_hp_after_lightning = host
        .play_world
        .as_ref()
        .unwrap()
        .ecs
        .get::<&AbilitySystemComp>(
            host.play_world.as_ref().unwrap().hecs_entity(slime_id).unwrap(),
        )
        .unwrap()
        .attributes
        .get_current("Health")
        .unwrap();
    assert!(
        slime_hp_after_lightning <= slime_hp_before_lightning - 35.0,
        "GA.ChainLightning on wet RiverTargetSlime must deal 2x shock damage (-36): before={slime_hp_before_lightning}, after={slime_hp_after_lightning}"
    );

    // 5. Activate `GA.FrostNova` targeting `RiverTargetSlime` in the river -> increases `frozen_cells`
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::GasActivateAbility {
            entity: hero_id,
            ability_id: "GA.FrostNova".into(),
            target: Some(slime_id),
        },
        None,
    )
    .expect("activate GA.FrostNova");
    host.step_sim(10, Some(1.0 / 60.0));
    let chem_after_frost = query_chem(&mut host);

    let frozen_after_frost = chem_after_frost["frozen_cells"].as_u64().unwrap_or(0);
    assert!(
        frozen_after_frost > frozen_before_frost,
        "GA.FrostNova must freeze river cells: before={frozen_before_frost}, after={frozen_after_frost} ({chem_after_frost})"
    );

    // Verify ZERO Luau runtime errors across all 3 elemental abilities
    let script_errors: Vec<_> = host
        .scripts
        .logs
        .iter()
        .filter(|l| l.level == ScriptLogLevel::Error)
        .collect();
    assert!(
        script_errors.is_empty(),
        "Expected 0 Luau script errors across all 3 elemental abilities, got: {script_errors:?}"
    );

    // 6. Blast `Watchtower` lower pillars -> upper tower detaches into DynamicRigid MPM debris (0 NaNs)
    let entities_before_tower_blast = host.play_world.as_ref().unwrap().entity_count();
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::DestructBlast {
            entity: Some(tower_id),
            world_center: [tower_pos.x, tower_pos.y + 0.6, tower_pos.z],
            radius: 1.9,
            power: 8.0,
            edit_persistent: false,
        },
        None,
    )
    .expect("blast watchtower lower pillars");
    host.step_sim(16, Some(1.0 / 60.0));
    let _ = query_chem(&mut host);

    let tower_play_voxels = query_voxels(&mut host, tower_id);
    assert!(
        tower_play_voxels < tower_edit_voxels,
        "Watchtower blast must remove lower voxels & detach upper island: before={tower_edit_voxels}, after={tower_play_voxels}"
    );
    let entities_after_tower_blast = host.play_world.as_ref().unwrap().entity_count();
    assert!(
        entities_after_tower_blast > entities_before_tower_blast
            || host.mpm.rigid_body_count() > 0,
        "Watchtower collapse must spawn DynamicRigid MPM debris (before_e={entities_before_tower_blast}, after_e={entities_after_tower_blast}, rb={})",
        host.mpm.rigid_body_count()
    );
    assert!(
        host.mpm.rigid_body_count() > 0 && host.mpm.particle_count() > 0,
        "Detached Watchtower debris must run in GPU MPM DynamicRigid solver (rb={}, p={})",
        host.mpm.rigid_body_count(),
        host.mpm.particle_count()
    );
    let mpm_stats_final = host.mpm.readback_stats(&gpu.device, &gpu.queue);
    assert_eq!(
        mpm_stats_final.nan_count, 0,
        "0 NaNs in falling Watchtower rigid debris + river MPM simulation"
    );

    // 7. Stop -> 100% lossless rollback of entity count, Watchtower/WoodenBridge voxels, and RiverTargetSlime Health!
    host.stop_play();
    let _ = query_chem(&mut host);

    assert!(host.play_world.is_none());
    assert!(!host.chemistry_surface.is_active());
    assert_eq!(
        host.state.world.entity_count(),
        edit_entity_count,
        "Stop must rollback all Play-spawned DebrisIsland & VFX entities"
    );
    assert_eq!(
        query_voxels(&mut host, bridge_id),
        bridge_edit_voxels,
        "Stop must restore WoodenBridge solid voxel count 100%"
    );
    assert_eq!(
        query_voxels(&mut host, tower_id),
        tower_edit_voxels,
        "Stop must restore Watchtower solid voxel count 100%"
    );

    let slime_edit_asc = host
        .state
        .world
        .ecs
        .get::<&AbilitySystemComp>(host.state.world.hecs_entity(slime_id).unwrap())
        .unwrap();
    let slime_base_hp = slime_edit_asc.attributes.get_base("Health").unwrap();
    let slime_curr_hp = slime_edit_asc.attributes.get_current("Health").unwrap();
    assert!(
        (slime_base_hp - 150.0).abs() < 1e-4 && (slime_curr_hp - 150.0).abs() < 1e-4,
        "Stop must restore RiverTargetSlime Health to 150.0 (base={slime_base_hp}, curr={slime_curr_hp})"
    );
}

#[test]
fn living_world_chain_lightning_dry_vs_wet_damage_parity() {
    use engine_chemistry::{EnvironmentFieldComp, EnvironmentFieldConfig};
    use engine_ecs::components::Transform;
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_gas::{AbilityDef, AbilitySystemComp, GameplayTag};

    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };
    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        200,
        None,
    );
    host.install_test_samples();
    host.scripts = LuauRuntime::new(workspace_scripts_root()).expect("LuauRuntime scripts dir");

    let mut world = GameWorld::new(SceneMeta::default());
    world.spawn_blueprint(EntityBlueprint { name: "DryChemField".into(),
..EntityBlueprint::default() }.with_comp("environment_field", &(EnvironmentFieldComp::new(EnvironmentFieldConfig {
            grid_x: 16,
            grid_z: 16,
            cell_size: 1.0,
            ..Default::default()
        }))));
    let mut caster_asc = AbilitySystemComp::default();
    caster_asc.attributes.define("Health", 200.0, None);
    caster_asc.grant_ability(AbilityDef {
        id: "GA.ChainLightning".into(),
        script_module: Some("abilities/chain_lightning".into()),
        input_key: Some("3".into()),
        ability_tags: vec![GameplayTag::new("Ability.Elemental.ChainLightning")],
        ..Default::default()
    });
    let caster_id = world.spawn_blueprint(EntityBlueprint { name: "DryCaster".into(),
transform: Transform {
            pos: [0.0, 0.0, 0.0],
            ..Transform::default()
        },
..EntityBlueprint::default() }.with_comp("ability_system", &(caster_asc)));
    let mut dry_target_asc = AbilitySystemComp::default();
    dry_target_asc.attributes.define("Health", 100.0, None);
    let target_id = world.spawn_blueprint(EntityBlueprint { name: "DryDummy".into(),
transform: Transform {
            pos: [2.0, 0.0, 0.0],
            ..Transform::default()
        },
..EntityBlueprint::default() }.with_comp("ability_system", &(dry_target_asc)));
    world.rebuild_children_and_transforms();

    host.state.world = world;
    host.state.dirty.full_asset_rebuild = true;
    let _ = host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.query",
        serde_json::to_value(EngineQuery::RuntimeMetrics).unwrap(),
    );

    host.enter_play();
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::GasActivateAbility {
            entity: caster_id,
            ability_id: "GA.ChainLightning".into(),
            target: Some(target_id),
        },
        None,
    )
    .expect("activate GA.ChainLightning on dry target");
    host.step_sim(2, Some(1.0 / 60.0));
    let _ = host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.query",
        serde_json::to_value(EngineQuery::RuntimeMetrics).unwrap(),
    );

    let dry_hp = host
        .play_world
        .as_ref()
        .unwrap()
        .ecs
        .get::<&AbilitySystemComp>(host.play_world.as_ref().unwrap().hecs_entity(target_id).unwrap())
        .unwrap()
        .attributes
        .get_current("Health")
        .unwrap();
    assert!(
        (dry_hp - 82.0).abs() < 0.5,
        "Dry uncharged target must take 1x shock damage (-18 -> 82 HP), got {dry_hp}"
    );
    host.stop_play();
}

/// Manual visual-verification capture harness (invoked via `-- --ignored --nocapture`)
/// that renders all 4 live Play-mode Living World showcase PNGs through the real GPU
/// `SplatRenderer` + `GpuChemistrySurface` + `MpmSolver` + `LuauRuntime` pipeline.
#[test]
#[ignore]
fn living_world_capture_visual_showcase_pngs() {
    use engine_chemistry::ElementKind;

    let out_dir = std::env::var("CODECLAW_SHOWCASE_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let _ = std::fs::create_dir_all(&out_dir);

    let gpu = GpuContext::new_headless().expect("headless GPU");
    let new_host = || {
        let mut host = EngineHost::new(
            &gpu.device,
            &gpu.queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            960,
            600,
            None,
        );
        host.install_test_samples();
        host.scripts = LuauRuntime::new(workspace_scripts_root()).expect("scripts");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::LoadPreset {
                name: "living_world".into(),
            },
            None,
        )
        .expect("load living_world");
        host.state.settings.apply_hd2d_pbr_preset();
        host.state.settings.pixel_scale = 3;
        host.preview_game_camera = true;
        host.adopt_primary_camera();
        host
    };

    let render_shot = |host: &mut EngineHost, filename: &str| {
        let out = out_dir.join(filename);
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.render_shot",
            serde_json::json!({ "out": out, "scale": 3 }),
        )
        .unwrap_or_else(|e| panic!("render_shot {filename} failed: {e:?}"));
    };

    // ── Shot 1: Fire & Wildfire Chemistry (`living_world_fire_chemistry.png`) ──
    {
        let mut host = new_host();
        let ents = host.state.world.list_entities(None);
        let hero_id = ents.iter().find(|e| e.name == "Elementalist").unwrap().id;
        let bridge_id = ents.iter().find(|e| e.name.contains("Bridge")).unwrap().id;
        let bridge_pos = host
            .state
            .world
            .ecs
            .get::<&GlobalTransform>(host.state.world.hecs_entity(bridge_id).unwrap())
            .unwrap()
            .0
            .w_axis
            .truncate();

        host.enter_play();
        host.step_sim(2, Some(1.0 / 60.0));
        // Spread wildfire across the bridge & forested hillside so fire & scorched char show vividly
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::GasActivateAbility {
                entity: hero_id,
                ability_id: "GA.FireballBlast".into(),
                target: Some(bridge_id),
            },
            None,
        )
        .expect("GA.FireballBlast");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryInject {
                entity: None,
                pos_xz: [bridge_pos.x - 1.5, bridge_pos.z + 1.2],
                radius: 2.8,
                element: ElementKind::Fire,
                strength: 1.0,
                edit_persistent: false,
            },
            None,
        )
        .expect("wildfire bank");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryInject {
                entity: None,
                pos_xz: [1.5, 2.2],
                radius: 2.6,
                element: ElementKind::Fire,
                strength: 1.0,
                edit_persistent: false,
            },
            None,
        )
        .expect("wildfire hillside");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryStep {
                steps: 14,
                dt: Some(1.0 / 20.0),
                edit_persistent: false,
            },
            None,
        )
        .expect("step wildfire");
        host.step_sim(4, Some(1.0 / 60.0));
        render_shot(&mut host, "living_world_fire_chemistry.png");
    }

    // ── Shot 2: Frost River + Chain Lightning + Composite Heatmap ──
    {
        let mut host = new_host();
        let ents = host.state.world.list_entities(None);
        let hero_id = ents.iter().find(|e| e.name == "Elementalist").unwrap().id;
        let slime_id = ents.iter().find(|e| e.name == "RiverTargetSlime").unwrap().id;
        let slime_pos = host
            .state
            .world
            .ecs
            .get::<&GlobalTransform>(host.state.world.hecs_entity(slime_id).unwrap())
            .unwrap()
            .0
            .w_axis
            .truncate();

        host.enter_play();
        host.step_sim(2, Some(1.0 / 60.0));
        // Freeze the central/upstream river basin with Frost Nova, then arc Chain Lightning along the wet downstream channel!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::GasActivateAbility {
                entity: hero_id,
                ability_id: "GA.FrostNova".into(),
                target: Some(slime_id),
            },
            None,
        )
        .expect("GA.FrostNova");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryInject {
                entity: None,
                pos_xz: [slime_pos.x - 1.2, slime_pos.z + 1.8],
                radius: 3.4,
                element: ElementKind::Frost,
                strength: 1.0,
                edit_persistent: false,
            },
            None,
        )
        .expect("extra frost");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryStep {
                steps: 6,
                dt: Some(1.0 / 20.0),
                edit_persistent: false,
            },
            None,
        )
        .expect("step frost");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::GasActivateAbility {
                entity: hero_id,
                ability_id: "GA.ChainLightning".into(),
                target: Some(slime_id),
            },
            None,
        )
        .expect("GA.ChainLightning");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryInject {
                entity: None,
                pos_xz: [slime_pos.x + 1.6, slime_pos.z - 1.0],
                radius: 3.0,
                element: ElementKind::Electricity,
                strength: 1.0,
                edit_persistent: false,
            },
            None,
        )
        .expect("river lightning");
        host.step_sim(3, Some(1.0 / 60.0));
        render_shot(&mut host, "living_world_frost_lightning.png");

        // Also inject a wildfire patch on the far hillside so the diagnostic heatmap shows ALL elemental layers simultaneously!
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryInject {
                entity: None,
                pos_xz: [2.4, 2.8],
                radius: 2.6,
                element: ElementKind::Fire,
                strength: 1.0,
                edit_persistent: false,
            },
            None,
        )
        .expect("heatmap wildfire");
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::ChemistryStep {
                steps: 8,
                dt: Some(1.0 / 20.0),
                edit_persistent: false,
            },
            None,
        )
        .expect("step composite heatmap");
        let heatmap_out = out_dir.join("living_world_chem_heatmap.png");
        host.handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.chem_export_heatmap",
            serde_json::json!({ "out": heatmap_out }),
        )
        .expect("export composite chemistry heatmap");
    }

    // ── Shot 3: Watchtower Pillar Collapse + Tumbling MPM Rigid Debris (`living_world_voxel_collapse.png`) ──
    {
        let mut host = new_host();
        let ents = host.state.world.list_entities(None);
        let towers: Vec<_> = ents
            .iter()
            .filter(|e| e.name.contains("Watchtower"))
            .collect();
        assert!(!towers.is_empty(), "need Watchtower for collapse capture");

        host.enter_play();
        host.step_sim(2, Some(1.0 / 60.0));
        // Blast the base pillars of BOTH watchtowers so upper stonework dramatically fractures & tumbles!
        for tw in towers {
            let pos = host
                .state
                .world
                .ecs
                .get::<&GlobalTransform>(host.state.world.hecs_entity(tw.id).unwrap())
                .unwrap()
                .0
                .w_axis
                .truncate();
            host.execute_command(
                &gpu.device,
                &gpu.queue,
                CommandSource::Cli,
                EngineCommand::DestructBlast {
                    entity: Some(tw.id),
                    world_center: [pos.x, pos.y + 0.65, pos.z],
                    radius: 2.1,
                    power: 9.0,
                    edit_persistent: false,
                },
                None,
            )
            .expect("blast watchtower pillars");
        }
        // Step 22 frames so detached upper towers visibly tip, break apart, and tumble under MPM gravity!
        host.step_sim(22, Some(1.0 / 60.0));
        render_shot(&mut host, "living_world_voxel_collapse.png");
    }
}
