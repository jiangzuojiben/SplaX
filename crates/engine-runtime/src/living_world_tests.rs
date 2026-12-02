use crate::host::EngineHost;
use engine_command::command::{CommandSource, EngineCommand, EngineQuery};
use engine_ecs::components::{AbilitySystemComp, GlobalTransform};
use engine_gpu::context::GpuContext;
use engine_scene::scene_doc::{SceneDoc, builtin_world_by_name};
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

    // 4. Activate `GA.FrostNova` targeting `RiverTargetSlime` in the river -> increases `frozen_cells`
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

    // 5. Activate `GA.ChainLightning` targeting `RiverTargetSlime` -> increases `charged_cells` & deals shock damage!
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
