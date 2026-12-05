use crate::host::EngineHost;
use engine_chemistry::ElementKind;
use engine_command::command::{CommandSource, EngineCommand, EngineQuery};
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{EntityId, GlobalTransform};
use engine_gpu::context::GpuContext;
use engine_pcg::{PcgNode, PcgWorldComp, PcgWorldRecipe, ZoneCoord, compile_world_recipe};
use engine_scene::scene_doc::SceneDoc;
use engine_splat::components::ProceduralSdfComp;
use engine_splat::paint::{PaintOp, SplatPaintLayerComp};
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_splat::types::{INSTANCE_FLAG_PER_SPLAT_MAT, unpack_kind_footprint_mat};
use engine_terrain::{TerrainBrushKind, TerrainBrushOp, TerrainComp, TerrainGenConfig};
use glam::{Mat4, Vec3, Vec4};
use std::path::PathBuf;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn new_headless_host(gpu: &GpuContext) -> EngineHost {
    let mut host = EngineHost::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        200,
        None,
    );
    host.install_test_samples();
    host
}

fn load_scene_into_host(host: &mut EngineHost, gpu: &GpuContext, rel_path: &str) -> SceneDoc {
    let path = workspace_root().join(rel_path);
    let doc = SceneDoc::load_from_path(&path)
        .unwrap_or_else(|e| panic!("Failed to load scene '{}': {e}", path.display()));
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::LoadSceneDoc {
            doc: doc.clone(),
            reframe: true,
        },
        None,
    )
    .unwrap_or_else(|e| panic!("LoadSceneDoc '{rel_path}' failed: {e}"));
    if !host.adopt_primary_camera() {
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::FrameCamera,
            None,
        )
        .expect("FrameCamera fallback");
    }
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    doc
}

fn find_entity_by_name(host: &EngineHost, name: &str) -> EntityId {
    host.active_world()
        .list_entities(None)
        .into_iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| panic!("Entity '{name}' not found in active world"))
        .id
}

fn entity_world_pos(host: &EngineHost, id: EntityId) -> Vec3 {
    let w = host.active_world();
    let e = w
        .hecs_entity(id)
        .unwrap_or_else(|| panic!("Missing hecs entity for {:?}", id));
    w.ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0.w_axis.truncate())
        .unwrap_or(Vec3::ZERO)
}

fn query_json(host: &mut EngineHost, gpu: &GpuContext, query: EngineQuery) -> serde_json::Value {
    host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.query",
        serde_json::to_value(query).expect("serialize EngineQuery"),
    )
    .expect("engine.query RPC")
}

fn query_voxel_solids(host: &mut EngineHost, gpu: &GpuContext, entity: EntityId) -> u64 {
    query_json(host, gpu, EngineQuery::DestructInspect { entity })["current_solid_count"]
        .as_u64()
        .expect("current_solid_count")
}

fn render_and_assert_non_black(host: &mut EngineHost, gpu: &GpuContext, label: &str) {
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    let eff_cam = host.effective_camera();
    let eff_settings = host.effective_render_settings();
    host.sync_scene_lighting(&eff_settings);
    let (w, h, rgba) = host.renderer.render_frame_to_rgba8(
        &gpu.device,
        &gpu.queue,
        &host.pool,
        &host.pool_splats_cpu,
        &eff_cam,
        &eff_settings,
        host.clock.sim_time,
        1,
    );
    assert!(
        w > 0 && h > 0 && rgba.len() == (w * h * 4) as usize,
        "{label}: invalid RGBA8 dimensions ({w}x{}, len={})",
        h,
        rgba.len()
    );
    let non_black_pixels = rgba
        .chunks_exact(4)
        .filter(|px| px[0] > 10 || px[1] > 10 || px[2] > 10)
        .count();
    assert!(
        non_black_pixels > 0,
        "{label}: rendered frame must contain non-black pixels"
    );
}

#[test]
fn chemistry_destruct_lab_scene_reactions_ice_melt_chain_blast_and_rollback() {
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let mut host = new_headless_host(&gpu);
    load_scene_into_host(&mut host, &gpu, "scenes/chemistry_destruct_lab.ron");

    let edit_entity_count = host.state.world.entity_count();
    let barrel_a_id = find_entity_by_name(&host, "OilBarrelA");
    let barrel_b_id = find_entity_by_name(&host, "OilBarrelB");
    let ice_id = find_entity_by_name(&host, "IceBlock");
    let metal_id = find_entity_by_name(&host, "MetalConductorPillar");
    let glass_id = find_entity_by_name(&host, "GlassScreen");
    let bridge_id = find_entity_by_name(&host, "CantileverBridge");
    let _stone_id = find_entity_by_name(&host, "StoneArchWall");
    let _crate_id = find_entity_by_name(&host, "CrateStack");
    let _statue_id = find_entity_by_name(&host, "DestructibleStatue");
    let _chem_id = find_entity_by_name(&host, "LabChemistryField");

    let barrel_a_edit = query_voxel_solids(&mut host, &gpu, barrel_a_id);
    let barrel_b_edit = query_voxel_solids(&mut host, &gpu, barrel_b_id);
    let ice_edit = query_voxel_solids(&mut host, &gpu, ice_id);
    let metal_edit = query_voxel_solids(&mut host, &gpu, metal_id);
    let glass_edit = query_voxel_solids(&mut host, &gpu, glass_id);
    let bridge_edit = query_voxel_solids(&mut host, &gpu, bridge_id);
    assert!(
        barrel_a_edit > 40
            && barrel_b_edit > 40
            && ice_edit > 40
            && metal_edit > 40
            && glass_edit > 40
            && bridge_edit > 60,
        "All destructible lab structures must materialize non-trivial solid volumes"
    );

    let barrel_a_pos = entity_world_pos(&host, barrel_a_id);
    let barrel_b_pos = entity_world_pos(&host, barrel_b_id);
    let ice_pos = entity_world_pos(&host, ice_id);
    let metal_pos = entity_world_pos(&host, metal_id);
    let glass_pos = entity_world_pos(&host, glass_id);
    let bridge_pos = entity_world_pos(&host, bridge_id);

    // 1. Enter Play mode -> verify chemistry field pre-seeding & GPU chemistry surface activation
    host.enter_play();
    host.step_sim(2, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    assert!(
        host.chemistry_surface.is_active(),
        "GpuChemistrySurface must activate in Play mode"
    );
    assert!(
        host.chemistry_surface.dispatch_count() > 0,
        "chemistry_surface.wgsl must dispatch in Play mode"
    );

    let chem_initial = query_json(&mut host, &gpu, EngineQuery::ChemistryInspect { entity: None });
    assert!(
        chem_initial["oil_cells"].as_u64().unwrap_or(0) > 0,
        "Lab must pre-seed flammable oil slick: {chem_initial}"
    );
    assert!(
        chem_initial["wet_cells"].as_u64().unwrap_or(0) > 0,
        "Lab must pre-seed standing water puddle: {chem_initial}"
    );
    assert!(
        chem_initial["frozen_cells"].as_u64().unwrap_or(0) > 0,
        "Lab must pre-seed frost patch under IceBlock: {chem_initial}"
    );
    assert!(
        chem_initial["conductive_cells"].as_u64().unwrap_or(0) > 0,
        "MetalConductorPillar must seed conductive cells: {chem_initial}"
    );

    // 2. Inject Fire near OilBarrelA & IceBlock -> verify oil ignition, chain detonation & Ice melting!
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::ChemistryInject {
            entity: None,
            pos_xz: [barrel_a_pos.x, barrel_a_pos.z],
            radius: 1.2,
            element: ElementKind::Fire,
            strength: 1.4,
            edit_persistent: false,
        },
        None,
    )
    .expect("inject fire at OilBarrelA");
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::ChemistryInject {
            entity: None,
            pos_xz: [ice_pos.x, ice_pos.z],
            radius: 1.2,
            element: ElementKind::Fire,
            strength: 1.6,
            edit_persistent: false,
        },
        None,
    )
    .expect("inject fire at IceBlock");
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
    .expect("step fire & ice melting chemistry");
    host.step_sim(4, Some(1.0 / 60.0));

    let chem_after_fire =
        query_json(&mut host, &gpu, EngineQuery::ChemistryInspect { entity: None });
    let max_temp = chem_after_fire["max_temp_c"].as_f64().unwrap_or(0.0);
    let burn_or_char = chem_after_fire["active_burn_cells"].as_u64().unwrap_or(0)
        + chem_after_fire["charred_cells"].as_u64().unwrap_or(0);
    assert!(
        max_temp > 180.0 && burn_or_char > 0,
        "Fire + Oil injection must ignite high-temp combustion: {chem_after_fire}"
    );

    let ice_after_fire = query_voxel_solids(&mut host, &gpu, ice_id);
    assert!(
        ice_after_fire < ice_edit,
        "Hot fire chemistry must melt IceBlock voxels: before={ice_edit}, after={ice_after_fire}"
    );

    let barrel_a_after_fire = query_voxel_solids(&mut host, &gpu, barrel_a_id);
    assert!(
        barrel_a_after_fire < barrel_a_edit,
        "Igniting OilBarrelA must burn/detonate its voxels: before={barrel_a_edit}, after={barrel_a_after_fire}"
    );

    // 3. Dry grass fire -> Water extinguish + steam quench, plus wet puddle chain lightning conductivity!
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::ChemistryInject {
            entity: None,
            pos_xz: [-3.0, 0.0],
            radius: 0.9,
            element: ElementKind::Fire,
            strength: 1.3,
            edit_persistent: false,
        },
        None,
    )
    .expect("ignite dry fuel patch");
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
    .expect("step dry fuel fire");

    let burning_sample = query_json(
        &mut host,
        &gpu,
        EngineQuery::ChemistrySample {
            entity: None,
            x: -3.0,
            z: 0.0,
        },
    );
    assert!(
        burning_sample["cell"]["burn"].as_f64().unwrap_or(0.0) > 0.2,
        "Dry fuel patch should be actively burning before water douse: {burning_sample}"
    );

    // Douse with Water -> quenches flames cleanly & drops temperature below ignition
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::ChemistryInject {
            entity: None,
            pos_xz: [-3.0, 0.0],
            radius: 1.6,
            element: ElementKind::Water,
            strength: 1.6,
            edit_persistent: false,
        },
        None,
    )
    .expect("douse burning fuel with Water");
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
    .expect("step water extinguish + steam");

    let quenched_sample = query_json(
        &mut host,
        &gpu,
        EngineQuery::ChemistrySample {
            entity: None,
            x: -3.0,
            z: 0.0,
        },
    );
    assert!(
        quenched_sample["cell"]["burn"].as_f64().unwrap_or(1.0) < 0.08,
        "Water must extinguish dry grass fire: {quenched_sample}"
    );
    assert!(
        quenched_sample["cell"]["temperature"].as_f64().unwrap_or(999.0) < 160.0,
        "Water + steam vaporization must cool cell below ignition: {quenched_sample}"
    );

    // Inject Electricity at west edge of the water puddle -> conducts to MetalConductorPillar!
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::ChemistryInject {
            entity: None,
            pos_xz: [1.0, metal_pos.z],
            radius: 0.55,
            element: ElementKind::Electricity,
            strength: 1.2,
            edit_persistent: false,
        },
        None,
    )
    .expect("inject electricity into water puddle");
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::ChemistryStep {
            steps: 2,
            dt: Some(1.0 / 30.0),
            edit_persistent: false,
        },
        None,
    )
    .expect("step chain lightning conduction");

    let metal_elec_sample = query_json(
        &mut host,
        &gpu,
        EngineQuery::ChemistrySample {
            entity: None,
            x: metal_pos.x,
            z: metal_pos.z,
        },
    );
    assert!(
        metal_elec_sample["conductive"].as_bool().unwrap_or(false),
        "Water + MetalConductorPillar cell must be conductive: {metal_elec_sample}"
    );
    assert!(
        metal_elec_sample["cell"]["charge"].as_f64().unwrap_or(0.0) > 0.12,
        "Electricity must conduct across wet puddle to MetalConductorPillar: {metal_elec_sample}"
    );

    // 4. DestructBlast on ExplicitCoords CantileverBridge, OilBarrel pair & hardness-gated Glass vs Metal
    let entities_before_bridge_blast = host.play_world.as_ref().unwrap().entity_count();
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::DestructBlast {
            entity: Some(bridge_id),
            world_center: [bridge_pos.x, bridge_pos.y + 0.64, bridge_pos.z],
            radius: 0.85,
            power: 4.0,
            edit_persistent: false,
        },
        None,
    )
    .expect("blast CantileverBridge center span");
    host.step_sim(10, Some(1.0 / 60.0));

    let bridge_after_blast = query_voxel_solids(&mut host, &gpu, bridge_id);
    assert!(
        bridge_after_blast < bridge_edit,
        "DestructBlast must sever CantileverBridge span: before={bridge_edit}, after={bridge_after_blast}"
    );
    let entities_after_bridge_blast = host.play_world.as_ref().unwrap().entity_count();
    assert!(
        entities_after_bridge_blast > entities_before_bridge_blast
            || host.mpm.rigid_body_count() > 0,
        "Severing ExplicitCoords CantileverBridge must detach a DebrisIsland (before_e={entities_before_bridge_blast}, after_e={entities_after_bridge_blast}, rb={})",
        host.mpm.rigid_body_count()
    );

    // Ensure OilBarrelB is blasted if not already chain-detonated by OilBarrelA
    let barrel_b_mid = query_voxel_solids(&mut host, &gpu, barrel_b_id);
    if barrel_b_mid == barrel_b_edit {
        host.execute_command(
            &gpu.device,
            &gpu.queue,
            CommandSource::Cli,
            EngineCommand::DestructBlast {
                entity: Some(barrel_b_id),
                world_center: [barrel_b_pos.x, barrel_b_pos.y + 0.45, barrel_b_pos.z],
                radius: 0.65,
                power: 3.5,
                edit_persistent: false,
            },
            None,
        )
        .expect("blast OilBarrelB");
        host.step_sim(4, Some(1.0 / 60.0));
    }
    let barrel_b_after = query_voxel_solids(&mut host, &gpu, barrel_b_id);
    assert!(
        barrel_b_after < barrel_b_edit,
        "OilBarrelB must lose voxels via chain detonation or direct blast: before={barrel_b_edit}, after={barrel_b_after}"
    );

    // Low-power blast (power 1.4): shatters Glass (hardness 0.45) while leaving Metal (hardness 4.5) 100% intact!
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::DestructBlast {
            entity: Some(glass_id),
            world_center: [glass_pos.x, glass_pos.y + 0.55, glass_pos.z],
            radius: 0.70,
            power: 1.4,
            edit_persistent: false,
        },
        None,
    )
    .expect("weak blast on GlassScreen");
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::DestructBlast {
            entity: Some(metal_id),
            world_center: [metal_pos.x, metal_pos.y + 0.55, metal_pos.z],
            radius: 0.70,
            power: 1.4,
            edit_persistent: false,
        },
        None,
    )
    .expect("weak blast on MetalConductorPillar");
    host.step_sim(4, Some(1.0 / 60.0));

    let glass_after = query_voxel_solids(&mut host, &gpu, glass_id);
    let metal_after = query_voxel_solids(&mut host, &gpu, metal_id);
    assert!(
        glass_after < glass_edit,
        "Power 1.4 blast must shatter GlassScreen (hardness 0.45): before={glass_edit}, after={glass_after}"
    );
    assert_eq!(
        metal_after, metal_edit,
        "Power 1.4 blast must leave MetalConductorPillar (hardness 4.5) 100% intact"
    );

    // 5. Render non-black RGBA8 frame of the live Play arena
    render_and_assert_non_black(&mut host, &gpu, "chemistry_destruct_lab_play");

    // 6. SceneDoc sparse overrides RON roundtrip on damaged Play world
    let bridge_before_ron = query_voxel_solids(&mut host, &gpu, bridge_id);
    assert!(bridge_before_ron < bridge_edit);
    let damaged_doc = SceneDoc::from_world(host.play_world.as_ref().expect("play_world"));
    let tmp_ron = std::env::temp_dir().join(format!(
        "splax_chem_destruct_sparse_rt_{}.ron",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&tmp_ron);
    damaged_doc
        .save_ron(&tmp_ron)
        .expect("save damaged SceneDoc RON");
    let reloaded_doc = SceneDoc::load_from_path(&tmp_ron).expect("reload damaged SceneDoc RON");
    let _ = std::fs::remove_file(&tmp_ron);
    let reloaded_world = reloaded_doc.to_world();
    let reloaded_bridge_id = reloaded_world
        .list_entities(None)
        .into_iter()
        .find(|e| e.name == "CantileverBridge")
        .expect("reloaded CantileverBridge")
        .id;
    let reloaded_bridge_ent = reloaded_world
        .hecs_entity(reloaded_bridge_id)
        .expect("reloaded CantileverBridge hecs entity");
    let reloaded_bridge_dv = reloaded_world
        .ecs
        .get::<&DestructibleVoxelComp>(reloaded_bridge_ent)
        .expect("reloaded DestructibleVoxelComp");
    assert!(
        !reloaded_bridge_dv.sparse_overrides.is_empty(),
        "Damaged CantileverBridge must persist sparse_overrides through SceneDoc RON roundtrip"
    );
    assert_eq!(
        reloaded_bridge_dv.volume_cow().solid_count() as u64,
        bridge_before_ron,
        "SceneDoc RON roundtrip must preserve exact carved voxel count"
    );

    // 7. Stop Play -> verify 100% lossless rollback of all voxel counts & entity count!
    host.stop_play();
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    assert!(host.play_world.is_none());
    assert!(!host.chemistry_surface.is_active());
    assert_eq!(
        host.state.world.entity_count(),
        edit_entity_count,
        "stop_play() must rollback all Play-spawned debris entities"
    );
    assert_eq!(
        query_voxel_solids(&mut host, &gpu, barrel_a_id),
        barrel_a_edit,
        "stop_play() must restore OilBarrelA voxel count"
    );
    assert_eq!(
        query_voxel_solids(&mut host, &gpu, barrel_b_id),
        barrel_b_edit,
        "stop_play() must restore OilBarrelB voxel count"
    );
    assert_eq!(
        query_voxel_solids(&mut host, &gpu, ice_id),
        ice_edit,
        "stop_play() must restore IceBlock voxel count"
    );
    assert_eq!(
        query_voxel_solids(&mut host, &gpu, bridge_id),
        bridge_edit,
        "stop_play() must restore CantileverBridge voxel count"
    );
    assert_eq!(
        query_voxel_solids(&mut host, &gpu, glass_id),
        glass_edit,
        "stop_play() must restore GlassScreen voxel count"
    );
    assert_eq!(
        query_voxel_solids(&mut host, &gpu, metal_id),
        metal_edit,
        "stop_play() must restore MetalConductorPillar voxel count"
    );
}

#[test]
fn pcg_biomes_lab_scene_compile_multizone_and_render() {
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let mut host = new_headless_host(&gpu);
    load_scene_into_host(&mut host, &gpu, "scenes/pcg_biomes_lab.ron");

    let edit_entity_count = host.state.world.entity_count();
    let pcg_id = find_entity_by_name(&host, "PcgController");
    let _terrain_id = find_entity_by_name(&host, "PcgTerrain");
    let _chem_id = find_entity_by_name(&host, "EnvironmentChemistry");

    // 1. Verify PcgInspect query reports expected recipe structure & multi-biome coverage
    let pcg_snap = query_json(&mut host, &gpu, EngineQuery::PcgInspect { entity: None });
    assert_eq!(pcg_snap["recipe_name"].as_str(), Some("PcgBiomesLab"));
    assert_eq!(pcg_snap["node_count"].as_u64(), Some(6));
    assert_eq!(pcg_snap["grid_dims"], serde_json::json!([40, 40]));
    let snap_hash = pcg_snap["recipe_hash"].as_u64().unwrap_or(0);
    assert_ne!(snap_hash, 0, "PcgInspect recipe_hash must be non-zero");
    assert!(
        pcg_snap["prop_count"].as_u64().unwrap_or(0) > 0,
        "PCG grammar must spawn landmarks: {pcg_snap}"
    );
    let hist = pcg_snap["biome_histogram"]
        .as_object()
        .expect("biome_histogram object");
    assert!(
        hist.len() >= 3,
        "PCG biomes lab should classify at least 3 distinct Whittaker biomes: {hist:?}"
    );
    let total_biome_cells: u64 = hist.values().filter_map(|v| v.as_u64()).sum();
    assert_eq!(
        total_biome_cells,
        40 * 40,
        "Biome histogram must account for all 40x40 cells"
    );

    // 2. Deterministic compilation & multi-zone ZoneCoord (0,0) vs (1,0) verification
    let base_recipe = {
        let pe = host.state.world.hecs_entity(pcg_id).expect("pcg entity");
        host.state
            .world
            .ecs
            .get::<&PcgWorldComp>(pe)
            .expect("PcgWorldComp")
            .recipe
            .clone()
    };

    let plan_z0_a = compile_world_recipe(&base_recipe);
    let plan_z0_b = compile_world_recipe(&base_recipe);
    assert_eq!(plan_z0_a.recipe_hash, snap_hash);
    assert_eq!(plan_z0_a.recipe_hash, plan_z0_b.recipe_hash);
    assert_eq!(plan_z0_a.props, plan_z0_b.props);
    assert_eq!(plan_z0_a.biome_histogram, plan_z0_b.biome_histogram);
    let grid_z0_a = plan_z0_a.terrain.materialize_grid();
    let grid_z0_b = plan_z0_b.terrain.materialize_grid();
    assert_eq!(grid_z0_a.heights, grid_z0_b.heights);
    assert_eq!(grid_z0_a.biomes, grid_z0_b.biomes);
    assert_eq!(grid_z0_a.flow, grid_z0_b.flow);

    let mut east_recipe = base_recipe.clone();
    east_recipe.zone = ZoneCoord { qx: 1, qz: 0 };
    let plan_z1_a = compile_world_recipe(&east_recipe);
    let plan_z1_b = compile_world_recipe(&east_recipe);
    assert_eq!(
        plan_z1_a.recipe_hash, plan_z1_b.recipe_hash,
        "Zone (1,0) compilation must be deterministic"
    );
    assert_ne!(
        plan_z1_a.recipe_hash, plan_z0_a.recipe_hash,
        "Zone (1,0) must have distinct recipe_hash from Zone (0,0)"
    );
    let grid_z1_a = plan_z1_a.terrain.materialize_grid();
    let grid_z1_b = plan_z1_b.terrain.materialize_grid();
    assert_eq!(grid_z1_a.heights, grid_z1_b.heights);
    assert_ne!(
        grid_z1_a.heights, grid_z0_a.heights,
        "Zone (1,0) must synthesize distinct adjacent terrain relief"
    );

    // Verify exact shared-edge height continuity across Zone (0,0) right border & Zone (1,0) left border
    // on continuous world-space BaseRelief noise (island_falloff = 0.0).
    let seam_recipe_z0 = PcgWorldRecipe {
        name: "SeamCheck".into(),
        seed: base_recipe.seed,
        zone: ZoneCoord { qx: 0, qz: 0 },
        grid_x: 32,
        grid_z: 32,
        cell_size: 0.25,
        chunk_size: 16,
        nodes: vec![PcgNode::BaseRelief {
            amplitude: 2.2,
            frequency: 0.16,
            octaves: 4,
            ridge_weight: 0.4,
            terrace_steps: None,
            island_falloff: 0.0,
        }],
    };
    let mut seam_recipe_z1 = seam_recipe_z0.clone();
    seam_recipe_z1.zone = ZoneCoord { qx: 1, qz: 0 };
    let seam_g0 = compile_world_recipe(&seam_recipe_z0)
        .terrain
        .materialize_grid();
    let seam_g1 = compile_world_recipe(&seam_recipe_z1)
        .terrain
        .materialize_grid();
    for iz in 0..seam_g0.grid_z {
        let h_right = seam_g0.height_at_vertex(seam_g0.grid_x - 1, iz);
        let h_left = seam_g1.height_at_vertex(0, iz);
        assert!(
            (h_right - h_left).abs() < 1e-4,
            "Multi-zone seam discontinuity at iz={iz}: zone(0,0) right={h_right} vs zone(1,0) left={h_left}"
        );
    }

    // 3. Render non-black RGBA8 frame
    render_and_assert_non_black(&mut host, &gpu, "pcg_biomes_lab_edit");

    // 4. Enter Play mode, mutate chemistry, then verify stop_play() rollback
    host.enter_play();
    host.step_sim(3, Some(1.0 / 60.0));
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::ChemistryInject {
            entity: None,
            pos_xz: [0.0, 0.0],
            radius: 1.5,
            element: ElementKind::Fire,
            strength: 1.2,
            edit_persistent: false,
        },
        None,
    )
    .expect("inject play fire in PCG lab");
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
    .expect("step play chemistry in PCG lab");
    render_and_assert_non_black(&mut host, &gpu, "pcg_biomes_lab_play");

    host.stop_play();
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    assert!(host.play_world.is_none());
    assert!(!host.chemistry_surface.is_active());
    assert_eq!(
        host.state.world.entity_count(),
        edit_entity_count,
        "stop_play() must rollback PCG lab cleanly to Edit entity count"
    );
}

#[test]
fn authoring_showcase_scene_ron_sdf_paint_sprite_and_render() {
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let mut host = new_headless_host(&gpu);
    load_scene_into_host(&mut host, &gpu, "scenes/authoring_showcase.ron");

    assert!(
        host.pool_splats_cpu.len() > 2000,
        "authoring_showcase.ron must assemble rich splats, got {}",
        host.pool_splats_cpu.len()
    );

    // 1. Verify advanced SDF primitives + domain modifiers survived RON serialization
    let spire_id = find_entity_by_name(&host, "TwistedHexSpire");
    let monolith_id = find_entity_by_name(&host, "PaintedRuneMonolith");
    let crown_id = find_entity_by_name(&host, "RadialCrystalCrown");
    let goblet_id = find_entity_by_name(&host, "LatheRoyalGoblet");
    let vine_id = find_entity_by_name(&host, "SplineVineArch");

    {
        let spire_sdf = host
            .state
            .world
            .ecs
            .get::<&ProceduralSdfComp>(host.state.world.hecs_entity(spire_id).unwrap())
            .expect("TwistedHexSpire ProceduralSdfComp");
        assert!(
            spire_sdf.modifiers.len() >= 2,
            "TwistedHexSpire must preserve Twist + Taper SDF modifiers"
        );
        let crown_sdf = host
            .state
            .world
            .ecs
            .get::<&ProceduralSdfComp>(host.state.world.hecs_entity(crown_id).unwrap())
            .expect("RadialCrystalCrown ProceduralSdfComp");
        assert!(
            !crown_sdf.modifiers.is_empty(),
            "RadialCrystalCrown must preserve RadialArray modifier"
        );
    }

    // 2. Verify SplatPaintLayerComp Stroke + ProjectionDecal + SurfaceCoat on PaintedRuneMonolith
    {
        let layer = host
            .state
            .world
            .ecs
            .get::<&SplatPaintLayerComp>(host.state.world.hecs_entity(monolith_id).unwrap())
            .expect("PaintedRuneMonolith SplatPaintLayerComp");
        assert!(
            layer.ops.iter().any(|op| matches!(op, PaintOp::Stroke { .. })),
            "PaintedRuneMonolith must contain PaintOp::Stroke"
        );
        assert!(
            layer
                .ops
                .iter()
                .any(|op| matches!(op, PaintOp::ProjectionDecal { .. })),
            "PaintedRuneMonolith must contain PaintOp::ProjectionDecal"
        );
        assert!(
            layer
                .ops
                .iter()
                .any(|op| matches!(op, PaintOp::SurfaceCoat { .. })),
            "PaintedRuneMonolith must contain PaintOp::SurfaceCoat"
        );
    }

    let monolith_inst_idx = *host
        .entity_to_instance
        .get(&monolith_id)
        .expect("PaintedRuneMonolith GPU instance");
    let monolith_inst = host.pool.instances_cpu[monolith_inst_idx as usize];
    assert_ne!(
        monolith_inst.entity_id_flags[2] & INSTANCE_FLAG_PER_SPLAT_MAT,
        0,
        "PaintedRuneMonolith must set INSTANCE_FLAG_PER_SPLAT_MAT"
    );
    let mut saw_gold = false;
    let mut saw_rune = false;
    let mut saw_moss = false;
    for (s, &sid) in host
        .pool_splats_cpu
        .iter()
        .zip(host.pool.splat_instance_ids_cpu.iter())
    {
        if sid == monolith_inst_idx {
            let (_, _, _, slot) = unpack_kind_footprint_mat(s.cov1_kind[3]);
            if slot == 2 {
                saw_gold = true;
            } else if slot == 3 {
                saw_rune = true;
            } else if slot == 5 {
                saw_moss = true;
            }
        }
    }
    assert!(saw_gold, "PaintedRuneMonolith must assemble Brushed Gold splats (slot 2)");
    assert!(saw_rune, "PaintedRuneMonolith must assemble Emissive Rune decal splats (slot 3)");
    assert!(saw_moss, "PaintedRuneMonolith must assemble Velvet Moss coat splats (slot 5)");

    // 3. Verify all 3 SpriteExtrudeComp entities + SDF hero entities assemble non-zero splats
    let count_entity_splats = |h: &EngineHost, eid: EntityId| -> usize {
        let Some(&inst_idx) = h.entity_to_instance.get(&eid) else {
            return 0;
        };
        h.pool
            .splat_instance_ids_cpu
            .iter()
            .filter(|&&sid| sid == inst_idx)
            .count()
    };

    for name in [
        "SpriteSwordInflated",
        "SpriteShieldBeveled",
        "SpritePotionFlat",
    ] {
        let sid = find_entity_by_name(&host, name);
        let ent = host.state.world.hecs_entity(sid).unwrap();
        assert!(
            host.state.world.ecs.get::<&SpriteExtrudeComp>(ent).is_ok(),
            "{name} must carry SpriteExtrudeComp"
        );
        let n = count_entity_splats(&host, sid);
        assert!(
            n > 0,
            "SpriteExtrudeComp entity '{name}' must assemble non-zero splats (got {n})"
        );
    }
    for (label, eid) in [
        ("TwistedHexSpire", spire_id),
        ("LatheRoyalGoblet", goblet_id),
        ("SplineVineArch", vine_id),
    ] {
        assert!(
            count_entity_splats(&host, eid) > 0,
            "SDF showcase entity '{label}' must assemble non-zero splats"
        );
    }

    // Raycast sanity check against extruded sprite
    let sword_id = find_entity_by_name(&host, "SpriteSwordInflated");
    let sword_hit = host.raycast_edit_world(Vec3::new(1.45, 0.72, 3.0), Vec3::NEG_Z, 10.0);
    assert!(sword_hit.hit, "Raycast should hit SpriteSwordInflated");
    assert_eq!(sword_hit.entity_id, Some(sword_id));

    // 4. Render non-black RGBA8 pixels cleanly
    render_and_assert_non_black(&mut host, &gpu, "authoring_showcase");
}

#[test]
fn terrain_valley_scene_brushes_undo_and_tilted_raycast() {
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let mut host = new_headless_host(&gpu);
    load_scene_into_host(&mut host, &gpu, "scenes/terrain_valley.ron");

    let terrain_id = find_entity_by_name(&host, "ValleyTerrain");

    let read_grid = |h: &EngineHost| -> (Vec<f32>, Vec<u8>) {
        let te = h.state.world.hecs_entity(terrain_id).expect("terrain entity");
        let tc = h
            .state
            .world
            .ecs
            .get::<&TerrainComp>(te)
            .expect("TerrainComp");
        let g = tc.materialize_grid();
        (g.heights, g.biomes)
    };

    let sample_terrain = |h: &mut EngineHost, x: f32, z: f32| -> (f32, u8) {
        let v = query_json(
            h,
            &gpu,
            EngineQuery::TerrainSample {
                entity: Some(terrain_id),
                x,
                z,
            },
        );
        (
            v["height"].as_f64().expect("height") as f32,
            v["biome_id"].as_u64().expect("biome_id") as u8,
        )
    };

    let (base_heights, base_biomes) = read_grid(&host);
    let (h_raise_before, _) = sample_terrain(&mut host, 0.8, 0.8);
    let (h_lower_before, _) = sample_terrain(&mut host, -1.2, 0.6);

    // 1. Exercise 5 TerrainBrushKind operations via CommandBus: Raise, Lower, Smooth, Flatten, PaintBiome
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::TerrainBrushStroke {
            entity: terrain_id,
            op: TerrainBrushOp {
                kind: TerrainBrushKind::Raise,
                center_xz: [0.8, 0.8],
                radius: 1.1,
                strength: 0.65,
                ..Default::default()
            },
        },
        None,
    )
    .expect("TerrainBrushKind::Raise");
    let (h_raise_after, _) = sample_terrain(&mut host, 0.8, 0.8);
    assert!(
        h_raise_after > h_raise_before + 0.35,
        "Raise brush must lift terrain height: before={h_raise_before:.3}, after={h_raise_after:.3}"
    );

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::TerrainBrushStroke {
            entity: terrain_id,
            op: TerrainBrushOp {
                kind: TerrainBrushKind::Lower,
                center_xz: [-1.2, 0.6],
                radius: 1.1,
                strength: 0.60,
                ..Default::default()
            },
        },
        None,
    )
    .expect("TerrainBrushKind::Lower");
    let (h_lower_after, _) = sample_terrain(&mut host, -1.2, 0.6);
    assert!(
        h_lower_after < h_lower_before - 0.30,
        "Lower brush must depress terrain height: before={h_lower_before:.3}, after={h_lower_after:.3}"
    );

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::TerrainBrushStroke {
            entity: terrain_id,
            op: TerrainBrushOp {
                kind: TerrainBrushKind::Smooth,
                center_xz: [0.8, 0.8],
                radius: 1.2,
                strength: 0.85,
                ..Default::default()
            },
        },
        None,
    )
    .expect("TerrainBrushKind::Smooth");
    let (h_smooth_after, _) = sample_terrain(&mut host, 0.8, 0.8);
    assert!(
        h_smooth_after.is_finite() && (h_smooth_after - h_raise_after).abs() > 1e-3,
        "Smooth brush must relax raised peak: raise={h_raise_after:.3}, smooth={h_smooth_after:.3}"
    );

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::TerrainBrushStroke {
            entity: terrain_id,
            op: TerrainBrushOp {
                kind: TerrainBrushKind::Flatten,
                center_xz: [1.6, -1.2],
                radius: 1.1,
                strength: 1.0,
                target_height: Some(1.25),
                ..Default::default()
            },
        },
        None,
    )
    .expect("TerrainBrushKind::Flatten");
    let (h_flatten_after, _) = sample_terrain(&mut host, 1.6, -1.2);
    assert!(
        (h_flatten_after - 1.25).abs() < 0.08,
        "Flatten brush must converge center to target_height=1.25, got {h_flatten_after:.3}"
    );

    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::TerrainBrushStroke {
            entity: terrain_id,
            op: TerrainBrushOp {
                kind: TerrainBrushKind::PaintBiome,
                center_xz: [-1.5, -1.5],
                radius: 1.0,
                strength: 1.0,
                biome_id: 4, // SnowPeak
                ..Default::default()
            },
        },
        None,
    )
    .expect("TerrainBrushKind::PaintBiome");
    let (_, painted_biome) = sample_terrain(&mut host, -1.5, -1.5);
    assert_eq!(
        painted_biome, 4,
        "PaintBiome brush must paint biome_id 4 (SnowPeak)"
    );

    let (post_heights, post_biomes) = read_grid(&host);
    assert_ne!(post_heights, base_heights);
    assert_ne!(post_biomes, base_biomes);

    // 2. Undo all 5 brush strokes -> verify exact vertex-by-vertex height & biome restoration
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::Undo { steps: 5 },
        None,
    )
    .expect("Undo 5 terrain brush strokes");
    let (undone_heights, undone_biomes) = read_grid(&host);
    assert_eq!(undone_heights.len(), base_heights.len());
    for (i, (&got, &want)) in undone_heights.iter().zip(base_heights.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-5,
            "Undo height mismatch at vertex {i}: got={got}, want={want}"
        );
    }
    assert_eq!(
        undone_biomes, base_biomes,
        "Undo must restore exact baseline biomes"
    );

    // 3. Redo all 5 brush strokes -> verify exact restoration of sculpted heights & painted biome
    host.execute_command(
        &gpu.device,
        &gpu.queue,
        CommandSource::Cli,
        EngineCommand::Redo { steps: 5 },
        None,
    )
    .expect("Redo 5 terrain brush strokes");
    let (redone_heights, redone_biomes) = read_grid(&host);
    for (i, (&got, &want)) in redone_heights.iter().zip(post_heights.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-5,
            "Redo height mismatch at vertex {i}: got={got}, want={want}"
        );
    }
    assert_eq!(
        redone_biomes, post_biomes,
        "Redo must restore exact sculpted biomes"
    );

    render_and_assert_non_black(&mut host, &gpu, "terrain_valley_sculpted");

    // 4. Verify tilted TerrainComp vertical raycast & `sample_world` with non-zero rotation
    let valley_tc = {
        let te = host.state.world.hecs_entity(terrain_id).unwrap();
        host.state
            .world
            .ecs
            .get::<&TerrainComp>(te)
            .unwrap()
            .clone()
    };
    let tilted_valley_mat = Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0))
        * Mat4::from_rotation_x(20.0f32.to_radians())
        * Mat4::from_rotation_z(-15.0f32.to_radians());
    let sample_tilted = valley_tc.sample_world(tilted_valley_mat, 1.0, -0.8);
    let ray_tilted = valley_tc
        .raycast_world(
            tilted_valley_mat,
            Vec3::new(1.0, 500.0, -0.8),
            Vec3::NEG_Y,
            1000.0,
        )
        .expect("Vertical raycast against tilted ValleyTerrain must hit");
    assert!(
        (sample_tilted.height - ray_tilted.position[1]).abs() < 1e-3,
        "Tilted sample_world height ({:.4}) must match vertical raycast hit ({:.4})",
        sample_tilted.height,
        ray_tilted.position[1]
    );
    assert!(
        (sample_tilted.pos[0] - 1.0).abs() < 1e-3 && (sample_tilted.pos[2] - (-0.8)).abs() < 1e-3,
        "Tilted sample_world must intersect exact world vertical line (1.0, *, -0.8), got {:?}",
        sample_tilted.pos
    );
    assert!(
        Vec3::from(sample_tilted.normal).distance(Vec3::from(ray_tilted.normal)) < 1e-3,
        "Tilted sample_world normal {:?} must match raycast normal {:?}",
        sample_tilted.normal,
        ray_tilted.normal
    );

    // Analytic check on a flat terrain plane tilted 25 deg around X:
    // sampled point must lie strictly on the rotated plane through origin with matching world normal & 25 deg slope.
    let mut flat_tc = TerrainComp::new(TerrainGenConfig {
        grid_x: 24,
        grid_z: 24,
        cell_size: 0.25,
        chunk_size: 8,
        amplitude: 0.0,
        water_level: None,
        ..Default::default()
    });
    flat_tc.ensure_grid();
    let plane_tilt = Mat4::from_rotation_x(25.0f32.to_radians());
    let expected_normal = (plane_tilt * Vec4::new(0.0, 1.0, 0.0, 0.0))
        .truncate()
        .normalize();
    let plane_sample = flat_tc.sample_world(plane_tilt, 0.0, 1.0);
    let plane_pos = Vec3::from(plane_sample.pos);
    assert!(
        plane_pos.dot(expected_normal).abs() < 2e-3,
        "Sampled point {plane_pos:?} must lie on 25 deg tilted plane (dot={:.5})",
        plane_pos.dot(expected_normal)
    );
    assert!(
        (plane_pos.x - 0.0).abs() < 1e-3 && (plane_pos.z - 1.0).abs() < 1e-3,
        "Tilted plane sample must stay on world vertical line (0, *, 1), got {plane_pos:?}"
    );
    assert!(
        Vec3::from(plane_sample.normal).distance(expected_normal) < 1e-2,
        "Tilted plane normal {:?} vs expected {:?}",
        plane_sample.normal,
        expected_normal
    );
    assert!(
        (plane_sample.slope_deg - 25.0).abs() < 0.5,
        "Tilted plane slope_deg should be ~25 deg, got {:.2}",
        plane_sample.slope_deg
    );
}
