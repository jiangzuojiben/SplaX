use engine_scene::scene_doc::spawn_compiled_world_plan;
use engine_core::camera::ProjectionMode;
use engine_render_config::render_settings::FootprintShape;
use engine_destruct::{DestructibleVoxelComp, VoxelRecipe};
use engine_ecs::components::{
    CameraComp, DirectionalLightComp, MpmBodyComp, MpmMaterialKind, ParticleVolumeComp, Transform,
};
use engine_gas::AbilitySystemComp;
use engine_pcg::PcgWorldComp;
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_gas::{
    AbilityDef, DurationPolicy, GameplayEffectDef, GameplayEffectModifier, GameplayTag,
    ModifierMagnitude, ModifierOp,
};
use engine_pcg::{PcgLandmarkKind, PcgWorldRecipe, WhittakerBiomeKind, compile_world_recipe};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_terrain::spline::{TerrainSplineKind, sample_catmull_rom};
use glam::{Mat4, Quat, Vec2, Vec3};

/// Build the flagship Wave 3 **"Living World"** showcase scene (`living_world`):
/// - Deterministic Whittaker multi-biome valley compiled from `PcgWorldRecipe::living_valley_default()`,
///   with winding watershed rivers, flush destructible `WoodenBridge`, stone `Watchtower`s,
///   explosive `OilBarrel`s, `CrateStack`, `PcgWorldComp`, and biome-seeded `EnvironmentFieldComp`.
/// - Playable **`Elementalist`** hero standing on the dry riverbank overlooking the bridge & watchtower,
///   armed with 3 emergent elemental GAS + Luau abilities:
///   - `[1]` `GA.FireballBlast` (`abilities/fireball_blast.luau`)
///   - `[2]` `GA.FrostNova` (`abilities/frost_nova.luau`)
///   - `[3]` `GA.ChainLightning` (`abilities/chain_lightning.luau`)
/// - **`RiverTargetSlime`** (elastic `MpmBodyComp` + GAS `Health = 150`) resting in the shallow river
///   near the bridge for wet-target shock amplification, frost freezing, and live MPM bounce.
/// - **`UpstreamWaterDrop`** (`MpmBodyComp(Fluid)` + `ParticleVolumeComp`) flowing downhill along the
///   watershed river channel.
/// - Crisp golden **`MainSun`** and diagonally framed primary **`MainCamera`**.
pub fn living_world_preset_world() -> GameWorld {
    let recipe = PcgWorldRecipe::living_valley_default().sanitized();
    let plan = compile_world_recipe(&recipe);

    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX — Living World Showcase".to_string(),
        default_res: 0.12,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.16, 0.25, 0.42],
    });

    // 1. PcgWorldComp controller (enables `splax pcg inspect` and Luau `ctx.pcg.get_seed()`)
    spawn_sample(&mut world, SampleBlueprint {
        name: "PcgController".into(),
        tags: vec!["pcg".into(), "living_world".into()],
        pcg_world: Some(PcgWorldComp {
            recipe: recipe.clone(),
            auto_compile_on_load: false,
            last_compiled_hash: plan.recipe_hash,
        }),
        ..Default::default()
    });

    // 2. Spawn compiled Whittaker terrain, biome-seeded EnvironmentFieldComp, and PCG landmarks
    let _receipt = spawn_compiled_world_plan(&mut world, &plan, true);

    let water_level = plan.terrain.config.water_level.unwrap_or(-0.22);
    let half_x = ((plan.terrain.config.grid_x.saturating_sub(1) as f32)
        * plan.terrain.config.cell_size
        * 0.5)
        .max(1.0);
    let half_z = ((plan.terrain.config.grid_z.saturating_sub(1) as f32)
        * plan.terrain.config.cell_size
        * 0.5)
        .max(1.0);
    let safe_x = (half_x - 1.15).max(1.0);
    let safe_z = (half_z - 1.15).max(1.0);

    let sample_at = |x: f32, z: f32| plan.terrain.sample_world(Mat4::IDENTITY, x, z);
    let in_safe_bounds = |p: Vec2| p.x.is_finite() && p.y.is_finite() && p.x.abs() <= safe_x && p.y.abs() <= safe_z;

    let mut occupied: Vec<(Vec2, f32)> = plan
        .props
        .iter()
        .map(|p| {
            let r = match p.kind {
                PcgLandmarkKind::DestructibleWatchtower => 1.35,
                PcgLandmarkKind::DestructibleWoodenBridge => 1.55,
                PcgLandmarkKind::DestructibleStoneWall | PcgLandmarkKind::DestructibleArchGate => {
                    1.25
                }
                PcgLandmarkKind::ExplosiveOilBarrel | PcgLandmarkKind::CampfireBrazier => 0.72,
                PcgLandmarkKind::BoulderCluster | PcgLandmarkKind::AncientPillar => 0.85,
            };
            (Vec2::new(p.pos[0], p.pos[2]), r)
        })
        .collect();

    let is_clear = |p: Vec2, extra_r: f32, occ: &[(Vec2, f32)]| -> bool {
        occ.iter().all(|&(op, or)| p.distance(op) >= or + extra_r)
    };

    // Locate wooden bridge, primary watchtower, and closest watershed river spline
    let bridge_prop = plan
        .props
        .iter()
        .find(|p| p.kind == PcgLandmarkKind::DestructibleWoodenBridge);
    let watchtower_prop = plan
        .props
        .iter()
        .find(|p| p.kind == PcgLandmarkKind::DestructibleWatchtower);

    let bridge_xz = bridge_prop
        .map(|p| Vec2::new(p.pos[0], p.pos[2]))
        .unwrap_or(Vec2::ZERO);
    let bridge_yaw_rad = bridge_prop.map(|p| p.yaw_deg.to_radians()).unwrap_or(0.0);
    let span_3d = Quat::from_rotation_y(bridge_yaw_rad) * Vec3::X;
    let bridge_span_xz = {
        let v = Vec2::new(span_3d.x, span_3d.z);
        if v.length_squared() > 1e-6 {
            v.normalize()
        } else {
            Vec2::X
        }
    };
    let river_dir_xz = Vec2::new(-bridge_span_xz.y, bridge_span_xz.x);

    let primary_river = plan
        .terrain
        .splines
        .iter()
        .filter(|s| s.kind == TerrainSplineKind::River && s.points_xz.len() >= 2)
        .min_by(|a, b| {
            let da = sample_catmull_rom(&a.points_xz, 8)
                .into_iter()
                .map(|(pt, _)| pt.distance_squared(bridge_xz))
                .fold(f32::INFINITY, f32::min);
            let db = sample_catmull_rom(&b.points_xz, 8)
                .into_iter()
                .map(|(pt, _)| pt.distance_squared(bridge_xz))
                .fold(f32::INFINITY, f32::min);
            da.total_cmp(&db)
        });

    // 3. Destructible Riverbank CrateStack near the bridge/watchtower approach
    let crate_xz = {
        let mut chosen = None;
        for &side in &[-1.0f32, 1.0] {
            for &dist in &[2.25f32, 2.75, 3.30, 1.85] {
                for &lat in &[1.15f32, -1.15, 0.55, -0.55, 1.75, -1.75] {
                    let cand = bridge_xz + bridge_span_xz * (side * dist) + river_dir_xz * lat;
                    if !in_safe_bounds(cand) || !is_clear(cand, 0.55, &occupied) {
                        continue;
                    }
                    let s = sample_at(cand.x, cand.y);
                    if !s.is_underwater
                        && s.height > water_level + 0.12
                        && s.slope_deg < 30.0
                        && s.biome_id != WhittakerBiomeKind::RiverCanyon.index()
                    {
                        chosen = Some(cand);
                        break;
                    }
                }
                if chosen.is_some() {
                    break;
                }
            }
            if chosen.is_some() {
                break;
            }
        }
        chosen.unwrap_or_else(|| {
            let fallback = bridge_xz + bridge_span_xz * 2.4;
            Vec2::new(fallback.x.clamp(-safe_x, safe_x), fallback.y.clamp(-safe_z, safe_z))
        })
    };
    let crate_y = sample_at(crate_xz.x, crate_xz.y).height;
    let mut crate_dv = DestructibleVoxelComp::new(
        VoxelRecipe::CrateStack {
            width: 4,
            height: 6,
            depth: 4,
        },
        0.18,
    );
    crate_dv.outline_group_id = 340;
    spawn_sample(&mut world, SampleBlueprint {
        name: "RiverbankCrateStack".into(),
        tags: vec![
            "destructible".into(),
            "crates".into(),
            "wood".into(),
            "pcg".into(),
        ],
        transform: Transform {
            pos: [crate_xz.x, crate_y, crate_xz.y],
            rot_deg: [0.0, bridge_yaw_rad.to_degrees() + 18.0, 0.0],
            scale: [1.0; 3],
        },
        destructible_voxel: Some(crate_dv),
        ..Default::default()
    });
    occupied.push((crate_xz, 0.75));

    // 4. Playable `Elementalist` Hero on the dry riverbank overlooking the wooden bridge & watchtower
    let hero_xz = {
        let mut best: Option<(Vec2, f32)> = None;
        for &side in &[1.0f32, -1.0] {
            for &dist in &[2.15f32, 2.55, 2.95, 3.35] {
                for &lat in &[0.0f32, 0.65, -0.65, 1.25, -1.25] {
                    let cand = bridge_xz + bridge_span_xz * (side * dist) + river_dir_xz * lat;
                    if !in_safe_bounds(cand) || !is_clear(cand, 0.55, &occupied) {
                        continue;
                    }
                    let s = sample_at(cand.x, cand.y);
                    if s.is_underwater
                        || s.height <= water_level + 0.10
                        || s.slope_deg > 34.0
                        || s.biome_id == WhittakerBiomeKind::RiverCanyon.index()
                    {
                        continue;
                    }
                    // Prefer elevated dry vantage with clear sightline to bridge & camera side (+X, +Z)
                    let vantage_score = s.height * 2.0 + (cand.x + cand.y) * 0.15 - dist * 0.35;
                    if best.map(|(_, sc)| vantage_score > sc).unwrap_or(true) {
                        best = Some((cand, vantage_score));
                    }
                }
            }
        }
        best.map(|(p, _)| p).unwrap_or_else(|| {
            let fallback = bridge_xz - bridge_span_xz * 2.2;
            Vec2::new(
                fallback.x.clamp(-safe_x, safe_x),
                fallback.y.clamp(-safe_z, safe_z),
            )
        })
    };
    let hero_y = sample_at(hero_xz.x, hero_xz.y).height;
    let hero_yaw_deg = {
        let d = bridge_xz - hero_xz;
        if d.length_squared() > 1e-6 {
            d.x.atan2(d.y).to_degrees()
        } else {
            0.0
        }
    };
    occupied.push((hero_xz, 0.70));

    let mut hero_asc = AbilitySystemComp::combat_starter(200.0, 150.0, 35.0);
    hero_asc.attributes.set_base("Armor", 12.0);
    hero_asc.initial_tags.push(GameplayTag::new("Faction.Player"));
    hero_asc
        .initial_tags
        .push(GameplayTag::new("Class.Elementalist"));

    hero_asc.grant_ability(AbilityDef {
        id: "GA.FireballBlast".into(),
        script_module: Some("abilities/fireball_blast.luau".into()),
        input_key: Some("1".into()),
        ability_tags: vec![GameplayTag::new("Ability.Elemental.FireballBlast")],
        activation_blocked_tags: vec![
            GameplayTag::new("State.Debuff.Stun"),
            GameplayTag::new("Cooldown.FireballBlast"),
        ],
        cost_effect: Some(GameplayEffectDef {
            id: "GE.FireballBlastCost".into(),
            duration_policy: DurationPolicy::Instant,
            modifiers: vec![GameplayEffectModifier {
                attribute: "Mana".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::ScalableFloat { value: -20.0 },
            }],
            ..Default::default()
        }),
        cooldown_effect: Some(GameplayEffectDef {
            id: "GE.FireballBlastCooldown".into(),
            duration_policy: DurationPolicy::Duration(1.5),
            granted_tags: vec![GameplayTag::new("Cooldown.FireballBlast")],
            ..Default::default()
        }),
        ..Default::default()
    });

    hero_asc.grant_ability(AbilityDef {
        id: "GA.FrostNova".into(),
        script_module: Some("abilities/frost_nova.luau".into()),
        input_key: Some("2".into()),
        ability_tags: vec![GameplayTag::new("Ability.Elemental.FrostNova")],
        activation_blocked_tags: vec![
            GameplayTag::new("State.Debuff.Stun"),
            GameplayTag::new("Cooldown.FrostNova"),
        ],
        cost_effect: Some(GameplayEffectDef {
            id: "GE.FrostNovaCost".into(),
            duration_policy: DurationPolicy::Instant,
            modifiers: vec![GameplayEffectModifier {
                attribute: "Mana".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::ScalableFloat { value: -18.0 },
            }],
            ..Default::default()
        }),
        cooldown_effect: Some(GameplayEffectDef {
            id: "GE.FrostNovaCooldown".into(),
            duration_policy: DurationPolicy::Duration(1.5),
            granted_tags: vec![GameplayTag::new("Cooldown.FrostNova")],
            ..Default::default()
        }),
        ..Default::default()
    });

    hero_asc.grant_ability(AbilityDef {
        id: "GA.ChainLightning".into(),
        script_module: Some("abilities/chain_lightning.luau".into()),
        input_key: Some("3".into()),
        ability_tags: vec![GameplayTag::new("Ability.Elemental.ChainLightning")],
        activation_blocked_tags: vec![
            GameplayTag::new("State.Debuff.Stun"),
            GameplayTag::new("Cooldown.ChainLightning"),
        ],
        cost_effect: Some(GameplayEffectDef {
            id: "GE.ChainLightningCost".into(),
            duration_policy: DurationPolicy::Instant,
            modifiers: vec![GameplayEffectModifier {
                attribute: "Mana".into(),
                op: ModifierOp::Add,
                magnitude: ModifierMagnitude::ScalableFloat { value: -22.0 },
            }],
            ..Default::default()
        }),
        cooldown_effect: Some(GameplayEffectDef {
            id: "GE.ChainLightningCooldown".into(),
            duration_policy: DurationPolicy::Duration(1.5),
            granted_tags: vec![GameplayTag::new("Cooldown.ChainLightning")],
            ..Default::default()
        }),
        ..Default::default()
    });

    let hero_id = spawn_sample(&mut world, SampleBlueprint {
        name: "Elementalist".into(),
        tags: vec![
            "player".into(),
            "hero".into(),
            "elementalist".into(),
            "gas".into(),
        ],
        transform: Transform {
            pos: [hero_xz.x, hero_y, hero_xz.y],
            rot_deg: [0.0, hero_yaw_deg, 0.0],
            scale: [1.0; 3],
        },
        ability_system: Some(hero_asc),
        ..Default::default()
    });

    // Readable pixel-art voxel/SDF knight-elementalist silhouette parented under `Elementalist`
    let mut spawn_hero_part = |name: &str,
                               pos: [f32; 3],
                               rot_deg: [f32; 3],
                               shape: SdfShape,
                               color: [u8; 3],
                               color_alt: Option<[u8; 3]>,
                               ramp_id: u8,
                               footprint: FootprintShape,
                               outline_id: u16,
                               emissive_intensity: f32,
                               emissive_color: [f32; 3]| {
        spawn_sample(&mut world, SampleBlueprint {
            name: name.into(),
            parent: Some(hero_id),
            tags: vec!["hero_part".into()],
            transform: Transform {
                pos,
                rot_deg,
                scale: [1.0; 3],
            },
            sdf: Some(ProceduralSdfComp {
                shape,
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.085),
                splat_scale: 0.92,
                anisotropy: 0.24,
                jitter: 0.12,
            }),
            material: Some(PixelMaterialComp {
                color,
                color_alt,
                color_noise: 0.06,
                ramp_id,
                footprint,
                opacity: 0.99,
                outline_group_id: outline_id,
                emissive_intensity,
                emissive_color,
                ..Default::default()
            }),
            ..Default::default()
        });
    };

    // Armored boots/legs standing cleanly on terrain surface (bottom ~ y=0.0)
    spawn_hero_part(
        "ElementalistLegL",
        [0.12, 0.24, 0.0],
        [0.0; 3],
        SdfShape::Capsule {
            radius: 0.085,
            half_height: 0.16,
        },
        [54, 66, 94],
        None,
        2,
        FootprintShape::Square,
        11,
        0.0,
        [0.0; 3],
    );
    spawn_hero_part(
        "ElementalistLegR",
        [-0.12, 0.24, 0.0],
        [0.0; 3],
        SdfShape::Capsule {
            radius: 0.085,
            half_height: 0.16,
        },
        [54, 66, 94],
        None,
        2,
        FootprintShape::Square,
        11,
        0.0,
        [0.0; 3],
    );
    // Cobalt armored surcoat & arcane chestplate
    spawn_hero_part(
        "ElementalistTorso",
        [0.0, 0.68, 0.0],
        [0.0; 3],
        SdfShape::RoundBox {
            half_extents: [0.24, 0.28, 0.17],
            radius: 0.06,
        },
        [56, 118, 224],
        Some([94, 162, 246]),
        3,
        FootprintShape::Square,
        12,
        0.0,
        [0.0; 3],
    );
    // Flowing crimson-indigo mantle cape
    spawn_hero_part(
        "ElementalistCape",
        [0.0, 0.64, -0.21],
        [10.0, 0.0, 0.0],
        SdfShape::RoundBox {
            half_extents: [0.22, 0.34, 0.04],
            radius: 0.02,
        },
        [214, 58, 76],
        Some([164, 38, 62]),
        7,
        FootprintShape::Square,
        13,
        0.0,
        [0.0; 3],
    );
    // Armored helm & golden crest plume
    spawn_hero_part(
        "ElementalistHead",
        [0.0, 1.14, 0.0],
        [0.0; 3],
        SdfShape::RoundBox {
            half_extents: [0.18, 0.18, 0.18],
            radius: 0.06,
        },
        [224, 236, 248],
        None,
        1,
        FootprintShape::Square,
        14,
        0.0,
        [0.0; 3],
    );
    spawn_hero_part(
        "ElementalistCrest",
        [0.0, 1.38, -0.02],
        [0.0; 3],
        SdfShape::RoundBox {
            half_extents: [0.05, 0.10, 0.16],
            radius: 0.03,
        },
        [254, 188, 62],
        None,
        6,
        FootprintShape::HardDisc,
        14,
        0.0,
        [0.0; 3],
    );
    // Left & right arms
    spawn_hero_part(
        "ElementalistArmL",
        [0.32, 0.76, 0.04],
        [0.0, 0.0, 14.0],
        SdfShape::Capsule {
            radius: 0.075,
            half_height: 0.18,
        },
        [182, 204, 228],
        None,
        1,
        FootprintShape::Square,
        15,
        0.0,
        [0.0; 3],
    );
    spawn_hero_part(
        "ElementalistArmR",
        [-0.32, 0.78, 0.10],
        [-24.0, 0.0, -12.0],
        SdfShape::Capsule {
            radius: 0.075,
            half_height: 0.18,
        },
        [244, 188, 66],
        None,
        6,
        FootprintShape::Square,
        15,
        0.0,
        [0.0; 3],
    );
    // Elemental Staff + glowing arcane orb held forward
    spawn_hero_part(
        "ElementalistStaff",
        [-0.38, 0.78, 0.30],
        [8.0, 0.0, 0.0],
        SdfShape::Cylinder {
            radius: 0.04,
            half_height: 0.66,
        },
        [136, 84, 52],
        None,
        4,
        FootprintShape::Square,
        16,
        0.0,
        [0.0; 3],
    );
    spawn_hero_part(
        "ElementalistOrb",
        [-0.38, 1.50, 0.38],
        [0.0; 3],
        SdfShape::Sphere { radius: 0.13 },
        [96, 232, 255],
        Some([255, 236, 136]),
        3,
        FootprintShape::HardDisc,
        16,
        2.4,
        [0.42, 0.88, 1.0],
    );

    // 5. `RiverTargetSlime` (Elastic MPM + GAS Health=150) positioned in the shallow river near the bridge
    let slime_xz = {
        let mut best: Option<(Vec2, f32)> = None;
        if let Some(river) = primary_river {
            for (pt, _) in sample_catmull_rom(&river.points_xz, 10) {
                if !in_safe_bounds(pt) {
                    continue;
                }
                let d_bridge = pt.distance(bridge_xz);
                // Keep clear of bridge pillars and FireballBlast (r=2.4m) while staying clearly visible near the bridge
                if !(2.65..=4.20).contains(&d_bridge) {
                    continue;
                }
                let s = sample_at(pt.x, pt.y);
                let is_river_wet = s.is_underwater
                    || s.water_depth > 0.01
                    || s.biome_id == WhittakerBiomeKind::RiverCanyon.index()
                    || s.flow[0].hypot(s.flow[1]) > 0.15;
                if !is_river_wet {
                    continue;
                }
                // Score prefers being close to ideal 3.0m downstream from bridge and strongly wet
                let score = -(d_bridge - 3.0).abs() + if s.is_underwater { 1.8 } else { 0.4 };
                if best.map(|(_, sc)| score > sc).unwrap_or(true) {
                    best = Some((pt, score));
                }
            }
        }
        best.map(|(p, _)| p).unwrap_or_else(|| {
            // Fallback along river direction offset from bridge
            let cand_a = bridge_xz + river_dir_xz * 1.85;
            let cand_b = bridge_xz - river_dir_xz * 1.85;
            let sa = sample_at(cand_a.x, cand_a.y);
            let sb = sample_at(cand_b.x, cand_b.y);
            let pick = if sa.water_depth >= sb.water_depth {
                cand_a
            } else {
                cand_b
            };
            Vec2::new(pick.x.clamp(-safe_x, safe_x), pick.y.clamp(-safe_z, safe_z))
        })
    };
    let slime_sample = sample_at(slime_xz.x, slime_xz.y);
    let slime_y = slime_sample.height.max(water_level - 0.10) + 0.40;
    let mut slime_asc = AbilitySystemComp::combat_starter(150.0, 0.0, 0.0);
    slime_asc
        .initial_tags
        .push(GameplayTag::new("Faction.Target"));
    slime_asc.initial_tags.push(GameplayTag::new("Creature.Slime"));
    spawn_sample(&mut world, SampleBlueprint {
        name: "RiverTargetSlime".into(),
        tags: vec![
            "mpm".into(),
            "elastic".into(),
            "target".into(),
            "enemy".into(),
            "gas".into(),
        ],
        transform: Transform {
            pos: [slime_xz.x, slime_y, slime_xz.y],
            ..Default::default()
        },
        sdf: Some(ProceduralSdfComp {
            shape: SdfShape::Sphere { radius: 0.38 },
            op: CsgOp::Union,
            modifiers: Vec::new(),
            res_override: Some(0.11),
            splat_scale: 0.94,
            anisotropy: 0.25,
            jitter: 0.14,
        }),
        material: Some(PixelMaterialComp {
            color: [246, 104, 152],
            color_alt: Some([255, 168, 206]),
            color_noise: 0.08,
            ramp_id: 5,
            footprint: FootprintShape::HardDisc,
            opacity: 0.98,
            outline_group_id: 42,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Elastic,
            youngs_modulus: 920.0,
            poissons_ratio: 0.30,
            density: 1.0,
            fill_interior: true,
            ..Default::default()
        }),
        ability_system: Some(slime_asc),
        ..Default::default()
    });
    occupied.push((slime_xz, 0.65));

    // 6. `UpstreamWaterDrop` (MpmBodyComp::Fluid + ParticleVolumeComp) upstream in the river channel
    let (fluid_xz, fluid_vel) = {
        let mut chosen: Option<(Vec2, [f32; 3])> = None;
        if let Some(river) = primary_river {
            let samples = sample_catmull_rom(&river.points_xz, 6);
            // Pick highest-elevation upstream sample safely inside the MPM grid bounds
            let mut best_up: Option<(Vec2, Vec2, f32)> = None;
            for (pt, tan) in &samples {
                if pt.x.abs() > (half_x - 1.35) || pt.y.abs() > (half_z - 1.35) {
                    continue;
                }
                if pt.distance(slime_xz) < 1.1 {
                    continue;
                }
                let h = sample_at(pt.x, pt.y).height;
                if best_up.map(|(_, _, bh)| h > bh).unwrap_or(true) {
                    best_up = Some((*pt, *tan, h));
                }
            }
            if let Some((pt, tan, _)) = best_up {
                let s = sample_at(pt.x, pt.y);
                let flow = Vec2::new(s.flow[0], s.flow[1]);
                let dir = if flow.length_squared() > 1e-4 {
                    flow.normalize()
                } else if tan.length_squared() > 1e-4 {
                    tan.normalize()
                } else {
                    river_dir_xz
                };
                chosen = Some((pt, [dir.x * 0.95, -0.25, dir.y * 0.95]));
            }
        }
        chosen.unwrap_or_else(|| {
            let p = Vec2::new(
                (bridge_xz.x - river_dir_xz.x * 2.8).clamp(-safe_x, safe_x),
                (bridge_xz.y - river_dir_xz.y * 2.8).clamp(-safe_z, safe_z),
            );
            (p, [river_dir_xz.x * 0.9, -0.25, river_dir_xz.y * 0.9])
        })
    };
    let fluid_y = sample_at(fluid_xz.x, fluid_xz.y).height.max(water_level) + 0.56;
    spawn_sample(&mut world, SampleBlueprint {
        name: "UpstreamWaterDrop".into(),
        tags: vec!["mpm".into(), "fluid".into(), "water".into()],
        transform: Transform {
            pos: [fluid_xz.x, fluid_y, fluid_xz.y],
            ..Default::default()
        },
        particle_volume: Some(ParticleVolumeComp {
            half_extents: [0.56, 0.22, 0.56],
            count: 260,
            radius: 0.068,
            seed: 2026,
        }),
        material: Some(PixelMaterialComp {
            color: [64, 224, 248],
            color_alt: Some([175, 246, 255]),
            color_noise: 0.12,
            ramp_id: 3,
            footprint: FootprintShape::HardDisc,
            opacity: 0.95,
            outline_group_id: 41,
            ..Default::default()
        }),
        mpm_body: Some(MpmBodyComp {
            material: MpmMaterialKind::Fluid,
            youngs_modulus: 320.0,
            poissons_ratio: 0.35,
            density: 1.0,
            initial_velocity: fluid_vel,
            fill_interior: false,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 7. Crisp Golden Afternoon `MainSun`
    spawn_sample(&mut world, SampleBlueprint {
        name: "MainSun".into(),
        tags: vec!["light".into(), "sun".into()],
        transform: Transform {
            pos: [6.5, 10.0, 5.0],
            rot_deg: [-42.0, 36.0, 0.0],
            scale: [1.0; 3],
        },
        directional_light: Some(DirectionalLightComp {
            color: [1.0, 0.96, 0.88],
            intensity: 1.0,
            ambient: 0.38,
            enabled: true,
            cast_shadows: true,
            ..Default::default()
        }),
        ..Default::default()
    });

    // 8. Diagonally Framed Primary `MainCamera` showcasing river, bridge, watchtower,
    //    oil barrels, Elementalist hero, and distant snowy alpine ridges!
    let mut focus = Vec3::new(bridge_xz.x, sample_at(bridge_xz.x, bridge_xz.y).height + 0.4, bridge_xz.y) * 0.45
        + Vec3::new(hero_xz.x, hero_y + 0.5, hero_xz.y) * 0.20
        + Vec3::new(0.0, sample_at(0.0, 0.0).height + 0.3, 0.0) * 0.15;
    if let Some(wt) = watchtower_prop {
        focus += Vec3::new(wt.pos[0], wt.pos[1] + 1.0, wt.pos[2]) * 0.20;
    } else {
        focus += Vec3::new(0.0, 0.5, 0.0) * 0.20;
    }
    let cam_yaw_deg = 42.0f32;
    let cam_pitch_deg = 33.0f32;
    let cam_dist = 15.8f32;
    let yaw_rad = cam_yaw_deg.to_radians();
    let pitch_rad = cam_pitch_deg.to_radians();
    let cam_back = Vec3::new(
        pitch_rad.cos() * yaw_rad.sin(),
        pitch_rad.sin(),
        pitch_rad.cos() * yaw_rad.cos(),
    )
    .normalize();
    let cam_eye = focus + cam_back * cam_dist;

    spawn_sample(&mut world, SampleBlueprint {
        name: "MainCamera".into(),
        tags: vec!["camera".into(), "main".into()],
        transform: Transform {
            pos: cam_eye.to_array(),
            rot_deg: [-cam_pitch_deg, cam_yaw_deg, 0.0],
            scale: [1.0; 3],
        },
        camera: Some(CameraComp {
            projection: ProjectionMode::Orthographic,
            fov_y_deg: 40.0,
            ortho_half_height: 6.45,
            near: 0.1,
            far: 140.0,
            focus_distance: cam_dist,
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
    use crate::builtin_world_by_name;
    use engine_assets::asset_server::AssetServer;
    use engine_chemistry::EnvironmentFieldComp;
    use engine_core::camera::OrbitCamera;
    use engine_ecs::components::GlobalTransform;
    use engine_scene::scene_doc::{
        SceneDoc, assemble_scene_instances, resolve_active_directional_light,
        resolve_primary_camera,
    };
    use engine_terrain::TerrainComp;

    #[test]
    fn living_world_preset_builds_complete_ecosystem_and_ron_roundtrips() {
        let world = builtin_world_by_name("living_world").expect("living_world preset");
        assert!(
            builtin_world_by_name("living-world").is_some(),
            "kebab-case alias must resolve"
        );

        let names: Vec<String> = world
            .list_entities(None)
            .into_iter()
            .map(|s| s.name)
            .collect();
        for required in [
            "PcgController",
            "PcgTerrain",
            "EnvironmentChemistry",
            "Elementalist",
            "RiverTargetSlime",
            "UpstreamWaterDrop",
            "RiverbankCrateStack",
            "MainSun",
            "MainCamera",
        ] {
            assert!(
                names.iter().any(|n| n == required),
                "Missing required Living World entity `{required}` in {names:?}"
            );
        }
        assert!(
            names.iter().any(|n| n.contains("Bridge")),
            "Living World must include a WoodenBridge landmark"
        );
        assert!(
            names.iter().any(|n| n.contains("Watchtower")),
            "Living World must include a Watchtower landmark"
        );
        assert!(
            names.iter().any(|n| n.contains("OilBarrel")),
            "Living World must include explosive OilBarrel landmarks"
        );

        // Verify Elementalist GAS stats & 3 elemental abilities
        let hero_id = world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "Elementalist")
            .unwrap()
            .id;
        let hero_e = world.hecs_entity(hero_id).unwrap();
        let hero_asc = world.ecs.get::<&AbilitySystemComp>(hero_e).unwrap();
        assert_eq!(hero_asc.attributes.get_base("Health"), Some(200.0));
        assert_eq!(hero_asc.attributes.get_base("Mana"), Some(150.0));
        assert_eq!(hero_asc.attributes.get_base("AttackPower"), Some(35.0));
        assert_eq!(hero_asc.granted_abilities.len(), 3);
        let ab_ids: Vec<&str> = hero_asc
            .granted_abilities
            .iter()
            .map(|a| a.def.id.as_str())
            .collect();
        assert!(ab_ids.contains(&"GA.FireballBlast"));
        assert!(ab_ids.contains(&"GA.FrostNova"));
        assert!(ab_ids.contains(&"GA.ChainLightning"));

        // Verify RiverTargetSlime sits on wet river chemistry cell & has Health=150
        let slime_id = world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "RiverTargetSlime")
            .unwrap()
            .id;
        let slime_e = world.hecs_entity(slime_id).unwrap();
        let slime_pos = world
            .ecs
            .get::<&GlobalTransform>(slime_e)
            .unwrap()
            .0
            .transform_point3(Vec3::ZERO);
        let slime_asc = world.ecs.get::<&AbilitySystemComp>(slime_e).unwrap();
        assert_eq!(slime_asc.attributes.get_base("Health"), Some(150.0));

        let chem_id = world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "EnvironmentChemistry")
            .unwrap()
            .id;
        let mut chem_clone: EnvironmentFieldComp = (*world
            .ecs
            .get::<&EnvironmentFieldComp>(world.hecs_entity(chem_id).unwrap())
            .unwrap())
        .clone();
        let terrain_id = world
            .list_entities(None)
            .into_iter()
            .find(|e| e.name == "PcgTerrain")
            .unwrap()
            .id;
        let terrain_ref = world
            .ecs
            .get::<&TerrainComp>(world.hecs_entity(terrain_id).unwrap())
            .unwrap();
        chem_clone.seed_from_terrain_with_overrides(&terrain_ref, Mat4::IDENTITY);
        let slime_chem = chem_clone
            .ensure_grid()
            .sample_world(slime_pos.x, slime_pos.z);
        assert!(
            slime_chem.cell.moisture >= 0.45,
            "RiverTargetSlime at {slime_pos:?} must sit on wet river cell (moisture={:.3})",
            slime_chem.cell.moisture
        );

        // Verify finite transforms across all entities + MainSun & MainCamera resolution
        for &id in world.entity_ids() {
            let e = world.hecs_entity(id).unwrap();
            let g = world.ecs.get::<&GlobalTransform>(e).unwrap().0;
            assert!(g.is_finite(), "Entity {:?} has non-finite GlobalTransform", id);
        }
        assert!(resolve_active_directional_light(&world).is_some());
        assert!(resolve_primary_camera(&world, &OrbitCamera::new_isometric()).is_some());

        // Verify SceneDoc RON roundtrip & GPU scene assembly
        let doc = SceneDoc::from_world(&world);
        let ron_str = ron::ser::to_string(&doc).expect("RON serialize living_world");
        let parsed: SceneDoc = ron::from_str(&ron_str).expect("RON parse living_world");
        assert_eq!(parsed.entities.len(), doc.entities.len());
        let rebuilt = parsed.to_world();
        assert_eq!(rebuilt.entity_count(), world.entity_count());

        let mut assets = AssetServer::new();
        let assembled = assemble_scene_instances(&rebuilt, &mut assets, None);
        assert!(
            assembled.local_splats.len() > 3000,
            "living_world must assemble rich terrain+voxel+actor splats (got {})",
            assembled.local_splats.len()
        );
        assert!(
            !assembled.chemistry_surface_bindings.is_empty(),
            "living_world must bind GPU ChemistrySurface"
        );
        assert!(
            !assembled.terrain_trail_bindings.is_empty(),
            "living_world must bind GPU TerrainTrails"
        );
    }
}

