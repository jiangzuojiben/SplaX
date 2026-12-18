//! Unified Runtime Bridge connecting `engine-physics` (`PhysicsWorld`), `engine-wind`,
//! `engine-water`, `engine-element`, KCC (`CharacterControllerComp`), and `EngineHost`'s Play world!
//!
//! Uses pre-allocated pooled splat entities for physical embers, flowing water tiles, and
//! multi-segment silk ribbons so steady-state Play frames perform ZERO splat rebuilds!

use crate::script_shim::ScriptStepOutput;
use engine_core::render_settings::FootprintShape;
use engine_ecs::components::{
    ColliderLayerComp, EffectiveActive, EntityId, GlobalTransform, Name, Tags, Transform,
};
use engine_ecs::world::{EntityBlueprint, GameWorld};
use engine_element::{
    ElementType, ElementalComp, ElementalRuntimeState, ElementalStepOutput,
    apply_element_to_entity, entity_world_pos,
};
use engine_gameplay::CharacterControllerComp;
use engine_physics::{
    FlowSourceInput, PhysicalParticleKind, PhysicsJointComp, PhysicsLayer, PhysicsShape,
    PhysicsWorld, RigidBodyComp, RigidBodyMode, SoftStrandComp, SoftStrandKind,
    WaterFlowSourceComp,
};
use engine_splat::sdf::SdfShape;
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_terrain::TerrainComp;
use engine_water::WaterQueryWorld;
use engine_wind::WindFieldState;
use glam::{EulerRot, Quat, Vec3};
use std::collections::{HashMap, HashSet};

const MAX_VISUAL_SPARKS: usize = 36;
const MAX_VISUAL_WATER_TILES: usize = 64;
const HIDDEN_POOL_POS: [f32; 3] = [0.0, -500.0, 0.0];

/// Pooled transient visual splat entities maintained during Play mode (cleared on Stop).
#[derive(Clone, Debug, Default)]
pub struct PhysicsVisualPools {
    pub spark_entities: Vec<EntityId>,
    pub water_tile_entities: Vec<EntityId>,
    pub ribbon_seg_entities: HashMap<EntityId, Vec<EntityId>>,
    pub strand_base_quats: HashMap<EntityId, Quat>,
    pub static_floor_y: f32,
    pub static_obstacles: Vec<(Vec3, Vec3)>, // (center, half_extents) for water bed baking
    pub flow_extinguish_cooldown: f32,
}

impl PhysicsVisualPools {
    pub fn clear(&mut self) {
        self.spark_entities.clear();
        self.water_tile_entities.clear();
        self.ribbon_seg_entities.clear();
        self.strand_base_quats.clear();
        self.static_floor_y = 0.0;
        self.static_obstacles.clear();
        self.flow_extinguish_cooldown = 0.0;
    }

    pub fn strand_entity_ids(&self) -> HashSet<EntityId> {
        self.strand_base_quats.keys().copied().collect()
    }
}

#[inline]
fn transform_quat(tr: &Transform) -> Quat {
    Quat::from_euler(
        EulerRot::YXZ,
        tr.rot_deg[1].to_radians(),
        tr.rot_deg[0].to_radians(),
        tr.rot_deg[2].to_radians(),
    )
}

#[inline]
fn quat_to_rot_deg(q: Quat) -> [f32; 3] {
    let (ry, rx, rz) = q.to_euler(EulerRot::YXZ);
    [rx.to_degrees(), ry.to_degrees(), rz.to_degrees()]
}

#[inline]
fn align_y_to_dir(dir: Vec3) -> Quat {
    let d = if dir.length_squared() > 1e-6 {
        dir.normalize()
    } else {
        Vec3::Y
    };
    if d.dot(Vec3::Y) < -0.999 {
        Quat::from_rotation_x(std::f32::consts::PI)
    } else {
        Quat::from_rotation_arc(Vec3::Y, d)
    }
}

/// Estimate analytical local half-extents of a `ProceduralSdfComp` shape.
pub fn estimate_sdf_local_half_extents(sdf: &ProceduralSdfComp) -> Vec3 {
    match &sdf.shape {
        SdfShape::Box { half_extents } | SdfShape::RoundBox { half_extents, .. } => {
            Vec3::from_array(*half_extents)
        }
        SdfShape::Sphere { radius } => Vec3::splat(*radius),
        SdfShape::Ellipsoid { radii } => Vec3::from_array(*radii),
        SdfShape::Cylinder { radius, half_height } => Vec3::new(*radius, *half_height, *radius),
        SdfShape::Capsule { radius, half_height } => {
            Vec3::new(*radius, *half_height + *radius, *radius)
        }
        SdfShape::Cone { radius, height } => Vec3::new(*radius, *height * 0.5, *radius),
        SdfShape::RoundedCone { r1, r2, height } => {
            let r = r1.max(*r2);
            Vec3::new(r, *height * 0.5, r)
        }
        SdfShape::Pyramid { half_width, height } => {
            Vec3::new(*half_width, *height * 0.5, *half_width)
        }
        SdfShape::HexPrism { radius, half_height } => Vec3::new(*radius, *half_height, *radius),
        SdfShape::Torus { major_radius, minor_radius } => {
            let r = *major_radius + *minor_radius;
            Vec3::new(r, *minor_radius, r)
        }
        _ => Vec3::splat(0.45),
    }
}

fn sample_terrain_or_floor_y(world: &GameWorld, x: f32, z: f32, default_floor: f32) -> f32 {
    for (_, (gt, tr, terr)) in world.ecs.query::<(&GlobalTransform, &Transform, &TerrainComp)>().iter() {
        let local_x = x - tr.pos[0];
        let local_z = z - tr.pos[2];
        let half_x = (terr.config.grid_x.saturating_sub(1) as f32) * terr.config.cell_size * 0.5;
        let half_z = (terr.config.grid_z.saturating_sub(1) as f32) * terr.config.cell_size * 0.5;
        if local_x.abs() <= half_x && local_z.abs() <= half_z {
            return terr.sample_world(gt.0, x, z).height;
        }
    }
    default_floor
}

/// Populate `PhysicsWorld` and pre-warm pooled visual splat entities when entering Play mode.
pub fn init_physics_world_for_play(
    world: &mut GameWorld,
    physics: &mut PhysicsWorld,
    pools: &mut PhysicsVisualPools,
) {
    physics.clear();
    pools.clear();

    let mut name_to_entity: HashMap<String, EntityId> = HashMap::new();
    let entity_ids = world.entity_ids().to_vec();
    for &id in &entity_ids {
        if let Some(n) = world.get_comp::<Name>(id) {
            name_to_entity.insert(n.0.clone(), id);
        }
    }

    let mut registered_rb_ids: HashSet<EntityId> = HashSet::new();
    let mut flow_source_positions: Vec<Vec3> = Vec::new();
    let mut best_floor_y: Option<f32> = None;

    // 1. Register explicit `RigidBodyComp` entities
    for &id in &entity_ids {
        if !world.is_self_active(id) {
            continue;
        }
        if let Some(rb) = world.get_comp::<RigidBodyComp>(id).map(|c| (*c).clone()) {
            if !rb.enabled {
                continue;
            }
            let tr = world.get_comp::<Transform>(id).map(|t| (*t).clone()).unwrap_or_default();
            let pos = world
                .get_comp::<GlobalTransform>(id)
                .map(|gt| gt.0.w_axis.truncate())
                .unwrap_or_else(|| Vec3::from_array(tr.pos));
            let rot = transform_quat(&tr);
            let scale = Vec3::from_array(tr.scale).abs().max(Vec3::splat(0.05));
            let auto_he = world
                .get_comp::<ProceduralSdfComp>(id)
                .map(|sdf| estimate_sdf_local_half_extents(&sdf) * scale);
            physics.add_body(id, rb, pos, rot, scale, auto_he);
            registered_rb_ids.insert(id);
        }
    }

    // 2. Register solid static scene obstacles (floors, platforms, walls) from `ProceduralSdfComp`
    //    so dynamic rigid bodies bounce off real level geometry and water flows around boxes/walls!
    for &id in &entity_ids {
        if registered_rb_ids.contains(&id) || !world.is_self_active(id) {
            continue;
        }
        if world.get_comp::<CharacterControllerComp>(id).is_some()
            || world.get_comp::<SoftStrandComp>(id).is_some()
            || world.get_comp::<WaterFlowSourceComp>(id).is_some()
        {
            continue;
        }
        if let Some(tags) = world.get_comp::<Tags>(id) {
            if tags.0.iter().any(|t| {
                t == "transient"
                    || t == "non_solid"
                    || t == "trigger_marker"
                    || t == "element_projectile"
                    || t == "element_sown_grass"
                    || t == "physics_pool"
            }) {
                continue;
            }
        }
        if let Some(cl) = world.get_comp::<ColliderLayerComp>(id) {
            if !cl.solid || cl.trigger_only {
                continue;
            }
        }
        // Skip Light foliage/grass entities from blocking rigid solids
        if let Some(el) = world.get_comp::<ElementalComp>(id) {
            if el.weight == engine_element::WeightClass::Light
                || el.primary == ElementType::Water
                || el.primary == ElementType::Wind
            {
                continue;
            }
        }
        let Some(sdf) = world.get_comp::<ProceduralSdfComp>(id).map(|s| (*s).clone()) else {
            continue;
        };
        let tr = world.get_comp::<Transform>(id).map(|t| (*t).clone()).unwrap_or_default();
        let pos = world
            .get_comp::<GlobalTransform>(id)
            .map(|gt| gt.0.w_axis.truncate())
            .unwrap_or_else(|| Vec3::from_array(tr.pos));
        let rot = transform_quat(&tr);
        let scale = Vec3::from_array(tr.scale).abs().max(Vec3::splat(0.05));
        let local_he = estimate_sdf_local_half_extents(&sdf);
        let world_he = local_he * scale;

        // Detect main arena ground slabs to set baseline floor height
        if world_he.x >= 8.0 && world_he.z >= 8.0 && world_he.y <= 1.2 && rot.angle_between(Quat::IDENTITY) < 0.05 {
            let top_y = pos.y + world_he.y;
            best_floor_y = Some(best_floor_y.map_or(top_y, |cur| cur.max(top_y)));
        } else if world_he.y >= 0.08 && world_he.x.max(world_he.z) <= 12.0 {
            pools.static_obstacles.push((pos, world_he));
        }

        let static_rb = RigidBodyComp {
            enabled: true,
            mode: RigidBodyMode::Static,
            shape: PhysicsShape::Box {
                half_extents: local_he.to_array(),
            },
            mass: 0.0,
            restitution: 0.25,
            friction: 0.62,
            layer_bits: PhysicsLayer::Default.bit(),
            mask_bits: 0xFF,
            ..Default::default()
        };
        physics.add_body(id, static_rb, pos, rot, scale, Some(world_he));
    }

    pools.static_floor_y = best_floor_y.unwrap_or(0.0);

    // 3. Register `PhysicsJointComp` mechanical constraints
    for &id in &entity_ids {
        if !world.is_self_active(id) {
            continue;
        }
        if let Some(joint) = world.get_comp::<PhysicsJointComp>(id).map(|j| (*j).clone()) {
            let conn = joint
                .connected_entity_name
                .as_deref()
                .and_then(|n| name_to_entity.get(n).copied());
            physics.add_joint(id, joint, conn);
        }
    }

    // 4. Register `SoftStrandComp` Verlet ribbons & flexible grass (plus multi-segment ribbon splat nodes!)
    let mut strand_entries: Vec<(EntityId, SoftStrandComp, Vec3, Quat, [u8; 3], [f32; 3], f32)> =
        Vec::new();
    for &id in &entity_ids {
        if !world.is_self_active(id) {
            continue;
        }
        if let Some(strand) = world.get_comp::<SoftStrandComp>(id).map(|s| (*s).clone()) {
            if !strand.enabled {
                continue;
            }
            let tr = world.get_comp::<Transform>(id).map(|t| (*t).clone()).unwrap_or_default();
            let pos = world
                .get_comp::<GlobalTransform>(id)
                .map(|gt| gt.0.w_axis.truncate())
                .unwrap_or_else(|| Vec3::from_array(tr.pos));
            let base_q = transform_quat(&tr);
            let (col, em_col, em_int) = world
                .get_comp::<PixelMaterialComp>(id)
                .map(|m| (m.color, m.emissive_color, m.emissive_intensity))
                .unwrap_or(([148, 255, 224], [0.48, 1.0, 0.84], 0.85));
            strand_entries.push((id, strand, pos, base_q, col, em_col, em_int));
        }
    }

    for (id, strand, pos, base_q, col, em_col, em_int) in strand_entries {
        let rest_dir = match strand.kind {
            SoftStrandKind::FlexibleGrass => Vec3::Y,
            SoftStrandKind::HangingChain => Vec3::NEG_Y,
            SoftStrandKind::SilkRibbon | SoftStrandKind::FlagStrip => base_q * Vec3::X,
        };
        physics.strands.register_strand(id, strand.clone(), pos, rest_dir);
        pools.strand_base_quats.insert(id, base_q);

        // Spawn lightweight billowing ribbon segments for SilkRibbon / FlagStrip so the whole
        // fluttering S-curve is physically visible & dippable in 3D space!
        if matches!(strand.kind, SoftStrandKind::SilkRibbon | SoftStrandKind::FlagStrip) {
            let elem_opt = world.get_comp::<ElementalComp>(id).map(|e| (*e).clone());
            let seg_count = (strand.segments as usize).clamp(3, 10);
            let mut seg_ids = Vec::with_capacity(seg_count);
            for s in 0..seg_count {
                let frac = (s as f32 + 0.5) / seg_count as f32;
                let width = (0.14 * (1.0 - 0.35 * frac)).max(0.06);
                let len = strand.segment_length * 0.58;
                let mat = PixelMaterialComp {
                    color: col,
                    color_alt: Some([228, 255, 248]),
                    color_noise: 0.08,
                    tint_override: true,
                    emissive_color: em_col,
                    emissive_intensity: (em_int + 0.35 * frac).clamp(0.15, 2.2),
                    roughness: 0.22,
                    opacity: 0.92,
                    footprint: FootprintShape::SoftGaussian,
                    ..Default::default()
                };
                let mut bp = EntityBlueprint {
                    name: format!("__RibbonSeg_{}_{}", id.0, s),
                    active: true,
                    tags: vec!["physics_pool".into(), "transient".into()],
                    transform: Transform {
                        pos: (pos + rest_dir * (s as f32 * strand.segment_length)).to_array(),
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::RoundBox {
                            half_extents: [width, len, 0.028],
                            radius: 0.015,
                        },
                        res_override: Some(0.055),
                        splat_scale: 1.08,
                        ..Default::default()
                    },
                )
                .with_comp("material", &mat)
                .with_comp(
                    "collider_layer",
                    &ColliderLayerComp {
                        solid: false,
                        trigger_only: false,
                        affects_nav: false,
                        ..Default::default()
                    },
                );
                // Inherit Wind Carrier elemental identity so aiming ANY segment of the fluttering
                // ribbon cleanly dips Wind!
                if let Some(ref ecomp) = elem_opt {
                    bp = bp.with_comp("elemental", ecomp);
                }
                seg_ids.push(world.spawn_blueprint(bp));
            }
            pools.ribbon_seg_entities.insert(id, seg_ids);
        }
    }

    // 5. Collect `WaterFlowSourceComp` positions and bake the 2.5D Shallow-Water bed heightfield!
    for &id in &entity_ids {
        if !world.is_self_active(id) {
            continue;
        }
        if let Some(src) = world.get_comp::<WaterFlowSourceComp>(id) {
            if src.enabled {
                flow_source_positions.push(entity_world_pos(world, id));
            }
        }
    }
    let flow_center = if !flow_source_positions.is_empty() {
        let sum = flow_source_positions.iter().copied().fold(Vec3::ZERO, |a, b| a + b);
        let avg = sum / flow_source_positions.len() as f32;
        [avg.x, avg.z]
    } else {
        [0.0, 0.0]
    };

    let base_floor = pools.static_floor_y;
    let obstacles_snapshot = pools.static_obstacles.clone();
    // Bake terrain + static ramps/boxes into the 2.5D shallow-water heightfield so water flows
    // naturally down slopes, over steps, and wraps cleanly around solid crates/walls!
    physics.water_flow.rebuild_bed(flow_center, |wx, wz| {
        let mut h = sample_terrain_or_floor_y(world, wx, wz, base_floor);
        for &(opos, ohe) in &obstacles_snapshot {
            if (wx - opos.x).abs() <= ohe.x && (wz - opos.z).abs() <= ohe.z {
                let top = opos.y + ohe.y;
                if top > h {
                    h = top;
                }
            }
        }
        h
    });

    // If this scene has active water flow sources OR active elemental/physics simulation,
    // pre-allocate our pooled spark & water tile splat entities ONCE so runtime frames are 0-alloc!
    let needs_pools = !flow_source_positions.is_empty()
        || !registered_rb_ids.is_empty()
        || world.ecs.query::<&ElementalComp>().iter().next().is_some();

    if needs_pools {
        ensure_spark_pool_allocated(world, pools);
        if !flow_source_positions.is_empty() {
            ensure_water_tile_pool_allocated(world, pools, [42, 178, 255]);
        }
        world.rebuild_children_and_transforms();
    }
}

fn ensure_spark_pool_allocated(world: &mut GameWorld, pools: &mut PhysicsVisualPools) -> bool {
    if !pools.spark_entities.is_empty() {
        return false;
    }
    for i in 0..MAX_VISUAL_SPARKS {
        let mat = PixelMaterialComp {
            color: [255, 192, 68],
            color_alt: Some([255, 108, 24]),
            color_noise: 0.15,
            tint_override: true,
            emissive_color: [1.0, 0.62, 0.14],
            emissive_intensity: 2.2,
            roughness: 0.2,
            opacity: 0.96,
            footprint: FootprintShape::Star,
            ..Default::default()
        };
        let bp = EntityBlueprint {
            name: format!("__PhysSpark_{i}"),
            active: true,
            tags: vec!["physics_pool".into(), "transient".into()],
            transform: Transform {
                pos: HIDDEN_POOL_POS,
                rot_deg: [0.0; 3],
                scale: [0.001; 3],
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Ellipsoid {
                    radii: [0.055, 0.11, 0.055],
                },
                res_override: Some(0.055),
                splat_scale: 1.15,
                ..Default::default()
            },
        )
        .with_comp("material", &mat)
        .with_comp(
            "collider_layer",
            &ColliderLayerComp {
                solid: false,
                trigger_only: false,
                affects_nav: false,
                ..Default::default()
            },
        );
        pools.spark_entities.push(world.spawn_blueprint(bp));
    }
    true
}

fn ensure_water_tile_pool_allocated(
    world: &mut GameWorld,
    pools: &mut PhysicsVisualPools,
    tint: [u8; 3],
) -> bool {
    if !pools.water_tile_entities.is_empty() {
        return false;
    }
    for i in 0..MAX_VISUAL_WATER_TILES {
        let mat = PixelMaterialComp {
            color: tint,
            color_alt: Some([128, 224, 255]),
            color_noise: 0.06,
            tint_override: true,
            emissive_color: [0.16, 0.65, 1.0],
            emissive_intensity: 0.55,
            roughness: 0.08,
            clear_coat: 0.92,
            clear_coat_roughness: 0.05,
            opacity: 0.84,
            footprint: FootprintShape::SoftGaussian,
            ..Default::default()
        };
        let mut water_elem = ElementalComp::preset(ElementType::Water);
        water_elem.solidified = true;
        water_elem.sync_material_visuals = false;
        let bp = EntityBlueprint {
            name: format!("__PhysWaterTile_{i}"),
            active: true,
            tags: vec!["physics_pool".into(), "transient".into()],
            transform: Transform {
                pos: HIDDEN_POOL_POS,
                rot_deg: [0.0; 3],
                scale: [0.001; 3],
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Cylinder {
                    radius: 0.34,
                    half_height: 0.055,
                },
                res_override: Some(0.08),
                splat_scale: 1.18,
                ..Default::default()
            },
        )
        .with_comp("material", &mat)
        .with_comp("elemental", &water_elem)
        .with_comp(
            "collider_layer",
            &ColliderLayerComp {
                solid: false,
                trigger_only: false,
                affects_nav: false,
                ..Default::default()
            },
        );
        pools.water_tile_entities.push(world.spawn_blueprint(bp));
    }
    true
}

/// Step `PhysicsWorld` for one fixed Play tick and sync all domains back into `play_world`,
/// returning any elemental reaction side effects triggered by physical embers or flowing water.
#[allow(clippy::too_many_arguments)]
pub fn step_play_physics_system(
    world: &mut GameWorld,
    physics: &mut PhysicsWorld,
    pools: &mut PhysicsVisualPools,
    wind_state: &WindFieldState,
    water_query: &WaterQueryWorld,
    element_runtime: &mut ElementalRuntimeState,
    sim_time: f32,
    dt: f32,
    script_out: &mut ScriptStepOutput,
) -> ElementalStepOutput {
    if !physics.config.enabled {
        return ElementalStepOutput::default();
    }

    // Fast skip for scenes with zero physics bodies, strands, water flow, or particles
    let has_water_sources = world.ecs.query::<&WaterFlowSourceComp>().iter().next().is_some();
    if physics.bodies.is_empty()
        && physics.strands.strands.is_empty()
        && physics.particles.is_empty()
        && !physics.water_flow.active
        && !has_water_sources
    {
        return ElementalStepOutput::default();
    }

    // 1. Collect active `WaterFlowSourceComp` springs
    let mut flow_sources = Vec::new();
    for (_, (&id, &eff, src)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &WaterFlowSourceComp)>()
        .iter()
    {
        if eff.0 && src.enabled {
            flow_sources.push(FlowSourceInput {
                world_pos: entity_world_pos(world, id),
                radius: src.radius,
                flow_rate: src.flow_rate,
                max_depth: src.max_depth,
                initial_vel_xz: src.initial_velocity,
                spread_speed: src.spread_speed,
                evaporation_rate: src.evaporation_rate,
                color: src.color,
            });
        }
    }

    // 2. Collect KCC character capsules for two-way pushing & grass parting
    let mut kcc_capsules: Vec<(EntityId, Vec3, Vec3, f32, f32)> = Vec::new();
    for (_, (&cid, &eff, cc)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &CharacterControllerComp)>()
        .iter()
    {
        if eff.0 && cc.enabled {
            let pos = entity_world_pos(world, cid);
            let snap = cc.inspect_snapshot();
            kcc_capsules.push((cid, pos, Vec3::from_array(snap.velocity), cc.radius, cc.height));
        }
    }

    // 3. Snapshot burning entity IDs for burning-grass thermal flutter
    let burning_ids: HashSet<EntityId> = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &ElementalComp)>()
        .iter()
        .filter_map(|(_, (&id, &eff, el))| {
            if eff.0 && el.is_actively_burning() {
                Some(id)
            } else {
                None
            }
        })
        .collect();

    // Sync any Kinematic rigid body transforms into PhysicsWorld before stepping
    for (_, (&id, &eff, rb)) in world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &RigidBodyComp)>()
        .iter()
    {
        if eff.0 && rb.mode == RigidBodyMode::Kinematic {
            let tr = world.get_comp::<Transform>(id).map(|t| (*t).clone()).unwrap_or_default();
            let pos = entity_world_pos(world, id);
            physics.update_kinematic_pose(id, pos, transform_quat(&tr), dt);
        }
    }

    let floor_y = pools.static_floor_y;

    // 4. Advance the unified Havok-class multi-domain solver!
    let step_ev = physics.step(
        dt,
        &flow_sources,
        &kcc_capsules,
        |p| {
            let s = wind_state.sample_world(p);
            Vec3::from_array(s.velocity)
        },
        |p| {
            let ws = water_query.sample_point(p, sim_time);
            if ws.hit {
                Some((ws.surface_y, [ws.flow_xz.x, ws.flow_xz.y]))
            } else {
                None
            }
        },
        |x, z| sample_terrain_or_floor_y(world, x, z, floor_y),
        |eid| burning_ids.contains(&eid),
    );

    // 5. Sync updated Dynamic Rigid Body transforms & live telemetry back into `play_world`
    for upd in &step_ev.body_updates {
        if !upd.sleeping || upd.lin_vel.length_squared() > 1e-6 {
            if let Some(mut tr) = world.get_comp_mut::<Transform>(upd.entity_id) {
                tr.pos = upd.pos.to_array();
                tr.rot_deg = quat_to_rot_deg(upd.rot);
            }
            script_out.dirty_instances.push(upd.entity_id);
        }
        if let Some(mut rb) = world.get_comp_mut::<RigidBodyComp>(upd.entity_id) {
            rb.linear_vel = upd.lin_vel.to_array();
            rb.angular_vel = upd.ang_vel.to_array();
            rb.sleeping = upd.sleeping;
            rb.submerged_fraction = upd.submerged_fraction;
            rb.contact_count = upd.contact_count;
            rb.last_impact_speed = upd.last_impact_speed;
        }
    }

    for broken_id in &step_ev.broken_joints {
        if let Some(mut j) = world.get_comp_mut::<PhysicsJointComp>(*broken_id) {
            j.broken = true;
        }
    }

    // 6. Sync Verlet Soft Strands (Flexible Grass sway + Multi-Segment Billowing Silk Ribbons!)
    for su in &step_ev.strand_updates {
        if let Some(seg_ids) = pools.ribbon_seg_entities.get(&su.entity_id) {
            // Update each billowing silk ribbon segment along the live Verlet chain!
            for (i, &seg_id) in seg_ids.iter().enumerate() {
                if i + 1 < su.nodes.len() {
                    let a = su.nodes[i];
                    let b = su.nodes[i + 1];
                    let mid = (a + b) * 0.5;
                    let dir = (b - a).normalize_or_zero();
                    let q = align_y_to_dir(dir);
                    if let Some(mut tr) = world.get_comp_mut::<Transform>(seg_id) {
                        tr.pos = mid.to_array();
                        tr.rot_deg = quat_to_rot_deg(q);
                    }
                    script_out.dirty_instances.push(seg_id);
                }
            }
        } else {
            // Flexible Grass / single-entity strand: tilt smoothly from rest pose!
            let base_q = pools
                .strand_base_quats
                .get(&su.entity_id)
                .copied()
                .unwrap_or(Quat::IDENTITY);
            if let Some(mut tr) = world.get_comp_mut::<Transform>(su.entity_id) {
                tr.rot_deg = quat_to_rot_deg((su.sway_quat * base_q).normalize());
            }
            script_out.dirty_instances.push(su.entity_id);
        }
    }

    // 7. Physical Particle Impacts -> Elemental Reactions (landing embers ignite combustibles!)
    let mut elem_out = ElementalStepOutput::default();
    if !step_ev.particle_impacts.is_empty() {
        let combustibles: Vec<(EntityId, Vec3)> = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &ElementalComp)>()
            .iter()
            .filter_map(|(_, (&id, &eff, el))| {
                if eff.0 && el.combustible && !el.is_actively_burning() {
                    Some((id, entity_world_pos(world, id)))
                } else {
                    None
                }
            })
            .collect();

        for imp in &step_ev.particle_impacts {
            if imp.kind == PhysicalParticleKind::FireEmber && imp.bounce_count <= 2 {
                for &(cid, cpos) in &combustibles {
                    if Some(cid) == imp.source_entity {
                        continue;
                    }
                    if cpos.distance(imp.pos) <= 0.82 {
                        apply_element_to_entity(
                            world,
                            element_runtime,
                            cid,
                            ElementType::Fire,
                            Some(imp.pos),
                            imp.source_entity,
                            None,
                            &mut elem_out,
                        );
                        break;
                    }
                }
            }
        }
    }

    // 8. Flowing Water extinguishes actively burning objects along its wet path!
    if physics.water_flow.active {
        pools.flow_extinguish_cooldown -= dt;
        if pools.flow_extinguish_cooldown <= 0.0 {
            pools.flow_extinguish_cooldown = 0.25;
            for &bid in &burning_ids {
                let bp = entity_world_pos(world, bid);
                let sample = physics.water_flow.sample_at(bp.x, bp.z);
                if sample.depth > 0.032 && (bp.y - sample.surface_y).abs() < 0.85 {
                    apply_element_to_entity(
                        world,
                        element_runtime,
                        bid,
                        ElementType::Water,
                        Some(bp),
                        None,
                        None,
                        &mut elem_out,
                    );
                }
            }
        }
    }
    // 9. Sync Pooled Physical Spark / Ember Visual Entities (0-allocation in steady state!)
    if !physics.particles.is_empty() {
        if ensure_spark_pool_allocated(world, pools) {
            script_out.structure_changed = true;
        }
    }
    if !pools.spark_entities.is_empty() {
        let items = physics.particles.active_render_items(pools.spark_entities.len());
        for (idx, &eid) in pools.spark_entities.iter().enumerate() {
            if let Some(&(pos, rad, col, em, kind)) = items.get(idx) {
                let s = (rad / 0.055).clamp(0.45, 2.2);
                if let Some(mut tr) = world.get_comp_mut::<Transform>(eid) {
                    tr.pos = pos.to_array();
                    tr.scale = if kind == PhysicalParticleKind::WaterDrop {
                        [s * 1.15, s * 0.85, s * 1.15]
                    } else {
                        [s, s * 1.25, s]
                    };
                }
                if let Some(mut mat) = world.get_comp_mut::<PixelMaterialComp>(eid) {
                    if mat.color != col {
                        mat.color = col;
                        mat.emissive_color = [
                            col[0] as f32 / 255.0,
                            col[1] as f32 / 255.0,
                            col[2] as f32 / 255.0,
                        ];
                        mat.emissive_intensity = em;
                    }
                }
                script_out.dirty_instances.push(eid);
            } else if let Some(mut tr) = world.get_comp_mut::<Transform>(eid) {
                if tr.pos[1] > -400.0 {
                    tr.pos = HIDDEN_POOL_POS;
                    tr.scale = [0.001; 3];
                    script_out.dirty_instances.push(eid);
                }
            }
        }
    }

    // 10. Sync Pooled 2.5D Flowing Water Surface Tiles!
    if physics.water_flow.active {
        if ensure_water_tile_pool_allocated(world, pools, physics.water_flow.tint_rgb) {
            script_out.structure_changed = true;
        }
    }
    if !pools.water_tile_entities.is_empty() {
        let cells = physics
            .water_flow
            .collect_wet_cells(0.014, pools.water_tile_entities.len());
        for (idx, &eid) in pools.water_tile_entities.iter().enumerate() {
            if let Some(cell) = cells.get(idx) {
                let h_scale = (cell.depth / 0.11).clamp(0.25, 3.2);
                let spd = cell.vel_xz[0].hypot(cell.vel_xz[1]);
                let yaw = if spd > 0.08 {
                    cell.vel_xz[0].atan2(cell.vel_xz[1]).to_degrees()
                } else {
                    0.0
                };
                let stretch = (1.0 + spd * 0.14).clamp(1.0, 1.55);
                if let Some(mut tr) = world.get_comp_mut::<Transform>(eid) {
                    tr.pos = [cell.pos[0], cell.pos[1] + 0.015, cell.pos[2]];
                    tr.rot_deg = [0.0, yaw, 0.0];
                    tr.scale = [1.05, h_scale, 1.05 * stretch];
                }
                script_out.dirty_instances.push(eid);
            } else if let Some(mut tr) = world.get_comp_mut::<Transform>(eid) {
                if tr.pos[1] > -400.0 {
                    tr.pos = HIDDEN_POOL_POS;
                    tr.scale = [0.001; 3];
                    script_out.dirty_instances.push(eid);
                }
            }
        }
    }

    world.rebuild_children_and_transforms();
    elem_out
}
