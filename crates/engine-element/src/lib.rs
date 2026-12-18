pub mod gas_bridge;
pub mod matrix;
pub mod sim;
pub mod types;

pub use gas_bridge::{
    ABILITY_BRUSH_CAST, ABILITY_BRUSH_DIP, ATTR_BRUSH_CHARGE, ATTR_BURN_LEVEL,
    ATTR_ELEMENT_INTEGRITY, ATTR_MAX_BRUSH_CHARGE, apply_gas_status_effect, build_burn_effect,
    build_conduct_effect, build_flourish_effect, build_frost_effect, build_reaction_custom_effect,
    make_custom_element_cue, make_reaction_cue, sync_brush_to_gas, sync_elemental_to_gas,
};
pub use matrix::{resolve_dual_reaction, resolve_dual_reaction_with_config, resolve_reaction};
pub use sim::{
    BrushCastResult, BrushDipResult, ElementalAudioCue, ElementalBlastImpulse,
    ElementalCameraShake, ElementalDebrisBurst, ElementalLightningArc, ElementalRayHit,
    ElementalRumble, ElementalRuntimeState, ElementalSparkEmit, ElementalStepOutput,
    ElementalVfxCue, ElementalWaterSplashEmit, ElementalWindImpulse, apply_element_to_entity,
    brush_cast, brush_dip, entity_world_pos, init_elemental_world_for_play,
    refresh_entity_visual_and_gas, resolve_effective_elemental, resolve_splat_element_at,
    spawn_element_projectile_burst, step_elemental_world, step_elemental_world_spatial,
    trigger_reaction_preview,
};
pub use types::{
    DipFeedbackConfig, ElementBrushComp, ElementProjectile, ElementProjectileProfile,
    ElementSkillConfig, ElementType, ElementalComp, MatrixOverrideRule, ProjectileMotionStyle,
    ProjectileShapeKind, ProjectileSpreadPattern, ReactionEffectDuration, ReactionEventRecord,
    ReactionKind, ReactionModifierOp, ReactionSlot, ReactionSpec, SplatElementZone, WeightClass,
    WindRestPose,
};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::components::{EntityId, Parent, Transform};
    use engine_ecs::registry::{ComponentRegistry, TypedComponent};
    use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
    use engine_gas::{AbilitySystemComp, GameplayTag};
    use glam::Vec3;
    use std::sync::Arc;

    fn test_world() -> GameWorld {
        let mut reg = ComponentRegistry::with_core_components();
        reg.register(
            TypedComponent::<ElementalComp>::new("elemental", "Elemental", "Gameplay", "⚗")
                .with_sanitize(ElementalComp::sanitize)
                .with_reset_runtime(ElementalComp::reset_runtime),
        );
        reg.register(
            TypedComponent::<ElementBrushComp>::new(
                "element_brush",
                "ElementBrush",
                "Gameplay",
                "🖌",
            )
            .with_sanitize(ElementBrushComp::sanitize)
            .with_reset_runtime(ElementBrushComp::reset_runtime),
        );
        reg.register(TypedComponent::<AbilitySystemComp>::new(
            "ability_system",
            "AbilitySystem",
            "Gameplay",
            "⚡",
        ));
        reg.register(TypedComponent::<engine_splat::ProceduralSdfComp>::new(
            "sdf",
            "ProceduralSdf",
            "Geometry",
            "🧊",
        ));
        reg.register(TypedComponent::<engine_splat::PixelMaterialComp>::new(
            "material",
            "PixelMaterial",
            "Rendering",
            "🎨",
        ));
        GameWorld::with_registry(SceneMeta::default(), Arc::new(reg))
    }

    fn spawn_elem(
        world: &mut GameWorld,
        name: &str,
        pos: Vec3,
        comp: ElementalComp,
    ) -> EntityId {
        world.spawn_blueprint(
            EntityBlueprint {
                name: name.into(),
                transform: Transform {
                    pos: pos.to_array(),
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("elemental", &comp)
            .with_comp("ability_system", &AbilitySystemComp::default()),
        )
    }

    /// Exhaustively verify ALL 64 ordered `(target, applied)` pairs match `策划案.md` verbatim.
    #[test]
    fn exhaustive_64_ordered_reaction_matrix() {
        use ElementType::*;
        use ReactionKind::*;

        let expected: &[(ElementType, ElementType, ReactionKind)] = &[
            // Target = Water
            (Water, Default, None),
            (Water, Earth, None),
            (Water, Water, None),
            (Water, Fire, Evaporate),
            (Water, Ice, None),
            (Water, Wind, None),
            (Water, Lightning, Conduct),
            (Water, Grass, Flourish),
            // Target = Earth
            (Earth, Default, None),
            (Earth, Earth, None),
            (Earth, Water, None),
            (Earth, Fire, Extinguish),
            (Earth, Ice, Frost),
            (Earth, Wind, None),
            (Earth, Lightning, Conduct),
            (Earth, Grass, Sow),
            // Target = Fire
            (Fire, Default, None),
            (Fire, Earth, Extinguish),
            (Fire, Water, Extinguish),
            (Fire, Fire, None),
            (Fire, Ice, LiquefyAndExtinguish),
            (Fire, Wind, Diffuse),
            (Fire, Lightning, Explode),
            (Fire, Grass, BurnLevel2),
            // Target = Ice
            (Ice, Default, None),
            (Ice, Earth, None),
            (Ice, Water, Freeze),
            (Ice, Fire, Liquefy),
            (Ice, Ice, None),
            (Ice, Wind, None),
            (Ice, Lightning, None),
            (Ice, Grass, None),
            // Target = Wind
            (Wind, Default, None),
            (Wind, Earth, None),
            (Wind, Water, None),
            (Wind, Fire, Diffuse),
            (Wind, Ice, None),
            (Wind, Wind, None),
            (Wind, Lightning, None),
            (Wind, Grass, None),
            // Target = Lightning
            (Lightning, Default, None),
            (Lightning, Earth, None),
            (Lightning, Water, Conduct),
            (Lightning, Fire, Explode),
            (Lightning, Ice, None),
            (Lightning, Wind, None),
            (Lightning, Lightning, None),
            (Lightning, Grass, None),
            // Target = Grass
            (Grass, Default, None),
            (Grass, Earth, Flourish),
            (Grass, Water, Flourish),
            (Grass, Fire, BurnLevel1),
            (Grass, Ice, Frost),
            (Grass, Wind, None),
            (Grass, Lightning, None),
            (Grass, Grass, None),
            // Target = Default
            (Default, Default, None),
            (Default, Earth, None),
            (Default, Water, None),
            (Default, Fire, None),
            (Default, Ice, None),
            (Default, Wind, None),
            (Default, Lightning, None),
            (Default, Grass, None),
        ];

        assert_eq!(expected.len(), 64);
        for &(target, applied, want) in expected {
            let got = resolve_reaction(target, applied);
            assert_eq!(
                got, want,
                "Mismatch for (target={:?}, applied={:?}): got {:?}, expected {:?}",
                target, applied, got, want
            );
        }
    }

    #[test]
    fn dual_element_secondary_coating_reacts_before_primary() {
        let r = resolve_dual_reaction(ElementType::Earth, Some(ElementType::Ice), ElementType::Fire);
        assert_eq!(
            r,
            Some((ReactionSlot::Secondary, ElementType::Ice, ReactionKind::Liquefy))
        );

        let r2 =
            resolve_dual_reaction(ElementType::Grass, Some(ElementType::Fire), ElementType::Water);
        assert_eq!(
            r2,
            Some((
                ReactionSlot::Secondary,
                ElementType::Fire,
                ReactionKind::Extinguish
            ))
        );

        let r3 =
            resolve_dual_reaction(ElementType::Earth, Some(ElementType::Ice), ElementType::Grass);
        assert_eq!(
            r3,
            Some((ReactionSlot::Primary, ElementType::Earth, ReactionKind::Sow))
        );
    }

    #[test]
    fn solidified_objects_resist_extinguish_burnout_and_explosion() {
        let mut world = test_world();
        let mut state = ElementalRuntimeState::new();

        let solid_fire = spawn_elem(
            &mut world,
            "SolidBrazier",
            Vec3::new(0.0, 0.0, 0.0),
            ElementalComp::preset(ElementType::Fire).with_solidified(true),
        );
        let normal_fire = spawn_elem(
            &mut world,
            "CampFire",
            Vec3::new(1.0, 0.0, 0.0),
            ElementalComp::preset(ElementType::Fire),
        );
        let solid_grass = spawn_elem(
            &mut world,
            "SolidGrass",
            Vec3::new(0.5, 0.0, 0.5),
            ElementalComp::preset(ElementType::Grass).with_solidified(true),
        );
        let normal_grass = spawn_elem(
            &mut world,
            "DryGrass",
            Vec3::new(0.8, 0.0, 0.5),
            ElementalComp::preset(ElementType::Grass),
        );

        init_elemental_world_for_play(&mut world, &mut state);

        let mut out = ElementalStepOutput::default();
        apply_element_to_entity(
            &mut world,
            &mut state,
            normal_fire,
            ElementType::Water,
            None,
            None,
            None,
            &mut out,
        );
        apply_element_to_entity(
            &mut world,
            &mut state,
            solid_fire,
            ElementType::Water,
            None,
            None,
            None,
            &mut out,
        );
        assert!(!world.is_self_active(normal_fire));
        assert!(world.is_self_active(solid_fire));

        apply_element_to_entity(
            &mut world,
            &mut state,
            solid_fire,
            ElementType::Lightning,
            None,
            None,
            None,
            &mut out,
        );
        assert!(world.is_self_active(solid_fire));
        assert!(world.is_self_active(solid_grass));
        assert!(!world.is_self_active(normal_grass));
    }

    #[test]
    fn conduct_chain_propagates_across_connected_water_without_infinite_loop() {
        let mut world = test_world();
        let mut state = ElementalRuntimeState::new();

        let w1 = spawn_elem(
            &mut world,
            "Pool1",
            Vec3::new(0.0, 0.0, 0.0),
            ElementalComp::preset(ElementType::Water),
        );
        let w2 = spawn_elem(
            &mut world,
            "Pool2",
            Vec3::new(1.8, 0.0, 0.0),
            ElementalComp::preset(ElementType::Water),
        );
        let w3 = spawn_elem(
            &mut world,
            "Pool3",
            Vec3::new(3.6, 0.0, 0.0),
            ElementalComp::preset(ElementType::Water),
        );
        let far = spawn_elem(
            &mut world,
            "FarPool",
            Vec3::new(12.0, 0.0, 0.0),
            ElementalComp::preset(ElementType::Water),
        );

        init_elemental_world_for_play(&mut world, &mut state);
        let mut out = ElementalStepOutput::default();
        let r = apply_element_to_entity(
            &mut world,
            &mut state,
            w1,
            ElementType::Lightning,
            None,
            None,
            None,
            &mut out,
        );
        assert_eq!(r, ReactionKind::Conduct);

        assert_eq!(
            world.get_comp::<ElementalComp>(w1).unwrap().secondary,
            Some(ElementType::Lightning)
        );
        assert_eq!(
            world.get_comp::<ElementalComp>(w2).unwrap().secondary,
            Some(ElementType::Lightning)
        );
        assert_eq!(
            world.get_comp::<ElementalComp>(w3).unwrap().secondary,
            Some(ElementType::Lightning)
        );
        assert_eq!(world.get_comp::<ElementalComp>(far).unwrap().secondary, None);
        assert!(world
            .get_comp::<AbilitySystemComp>(w2)
            .unwrap()
            .has_tag(&GameplayTag::new("Element.State.Conducting")));
    }

    #[test]
    fn nested_composite_parts_and_brush_dip_cast_gas_sync() {
        let mut world = test_world();
        let mut state = ElementalRuntimeState::new();

        let base = spawn_elem(
            &mut world,
            "TorchBase",
            Vec3::ZERO,
            ElementalComp::preset(ElementType::Earth).with_solidified(true),
        );
        let shaft = spawn_elem(
            &mut world,
            "TorchShaft",
            Vec3::new(0.0, 0.6, 0.0),
            ElementalComp::preset(ElementType::Grass),
        );
        let tip = spawn_elem(
            &mut world,
            "TorchTip",
            Vec3::new(0.0, 1.2, 0.0),
            ElementalComp::preset(ElementType::Fire),
        );
        world.insert_comp(shaft, Parent(base));
        world.insert_comp(tip, Parent(shaft));
        world.rebuild_children_and_transforms();

        let painter = world.spawn_blueprint(
            EntityBlueprint {
                name: "Painter".into(),
                transform: Transform {
                    pos: [0.0, 0.0, 3.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("element_brush", &ElementBrushComp::default())
            .with_comp("ability_system", &AbilitySystemComp::default()),
        );
        init_elemental_world_for_play(&mut world, &mut state);

        let mut out = ElementalStepOutput::default();
        let dip = brush_dip(&mut world, &mut state, painter, tip, None, &mut out);
        assert!(dip.dipped);
        assert_eq!(dip.element, ElementType::Fire);
        assert!((dip.charge - 100.0).abs() < 1e-3);
        assert!(world
            .get_comp::<AbilitySystemComp>(painter)
            .unwrap()
            .has_tag(&GameplayTag::new("Brush.Held.Fire")));

        let cast = brush_cast(
            &mut world,
            &mut state,
            painter,
            Vec3::new(0.0, 1.0, 2.5),
            Vec3::NEG_Z,
            &mut out,
        );
        assert!(cast.cast);
        assert_eq!(cast.element, ElementType::Fire);
        assert!(cast.projectiles_spawned >= 1);
        assert!((cast.charge_remaining - 90.0).abs() < 1e-3);
        assert!(
            (world
                .get_comp::<AbilitySystemComp>(painter)
                .unwrap()
                .attributes
                .get_current(ATTR_BRUSH_CHARGE)
                .unwrap()
                - 90.0)
                .abs()
                < 1e-3
        );
    }

    #[test]
    fn wind_drives_procedural_sway_on_light_grass_but_not_heavy_earth() {
        let mut world = test_world();
        let mut state = ElementalRuntimeState::new();

        let _wind = spawn_elem(
            &mut world,
            "Breeze",
            Vec3::new(-1.0, 0.0, 0.0),
            ElementalComp::preset(ElementType::Wind).with_wind([1.0, 0.0, 0.0], 2.5, 8.0),
        );
        let grass = spawn_elem(
            &mut world,
            "LightGrass",
            Vec3::new(1.0, 0.0, 0.0),
            ElementalComp::preset(ElementType::Grass),
        );
        let earth = spawn_elem(
            &mut world,
            "HeavyRock",
            Vec3::new(1.0, 0.0, 1.0),
            ElementalComp::preset(ElementType::Earth),
        );

        init_elemental_world_for_play(&mut world, &mut state);
        for _ in 0..20 {
            let _ = step_elemental_world(
                &mut world,
                &mut state,
                1.0 / 60.0,
                Vec3::ZERO,
                |_, _, _, _, _| None,
            );
        }

        let grass_rot = world.get_comp::<Transform>(grass).unwrap().rot_deg;
        let earth_rot = world.get_comp::<Transform>(earth).unwrap().rot_deg;
        let grass_mag = grass_rot[0].abs() + grass_rot[1].abs() + grass_rot[2].abs();
        let earth_mag = earth_rot[0].abs() + earth_rot[1].abs() + earth_rot[2].abs();
        assert!(grass_mag > 3.0, "Light grass must sway in wind, got {:?}", grass_rot);
        assert!(earth_mag < 1e-3, "Heavy earth must not sway, got {:?}", earth_rot);
    }

    #[test]
    fn liquefy_and_extinguish_extinguishes_fire_and_melts_ice_to_water() {
        let mut world = test_world();
        let mut state = ElementalRuntimeState::new();

        let fire = spawn_elem(
            &mut world,
            "Flame",
            Vec3::ZERO,
            ElementalComp::preset(ElementType::Fire),
        );
        let ice = spawn_elem(
            &mut world,
            "IceCube",
            Vec3::new(0.5, 0.0, 0.0),
            ElementalComp::preset(ElementType::Ice),
        );
        init_elemental_world_for_play(&mut world, &mut state);

        let mut out = ElementalStepOutput::default();
        let r = apply_element_to_entity(
            &mut world,
            &mut state,
            fire,
            ElementType::Ice,
            None,
            Some(ice),
            None,
            &mut out,
        );
        assert_eq!(r, ReactionKind::LiquefyAndExtinguish);
        assert!(!world.is_self_active(fire), "Fire must be extinguished");
        assert_eq!(
            world.get_comp::<ElementalComp>(ice).unwrap().primary,
            ElementType::Water,
            "Reacting Ice must melt to Water"
        );
    }

    #[test]
    fn sow_spawns_grass_and_respects_density_cap() {
        let mut world = test_world();
        let mut state = ElementalRuntimeState::new();

        let mut earth_comp = ElementalComp::preset(ElementType::Earth);
        earth_comp.max_sown_sprouts = 2;
        let earth = spawn_elem(&mut world, "Soil", Vec3::ZERO, earth_comp);
        init_elemental_world_for_play(&mut world, &mut state);

        let mut out = ElementalStepOutput::default();
        apply_element_to_entity(
            &mut world,
            &mut state,
            earth,
            ElementType::Grass,
            Some(Vec3::new(0.0, 0.0, 0.0)),
            None,
            None,
            &mut out,
        );
        apply_element_to_entity(
            &mut world,
            &mut state,
            earth,
            ElementType::Grass,
            Some(Vec3::new(0.1, 0.0, 0.0)),
            None,
            None,
            &mut out,
        );
        assert_eq!(world.get_comp::<ElementalComp>(earth).unwrap().sown_count, 1);

        apply_element_to_entity(
            &mut world,
            &mut state,
            earth,
            ElementType::Grass,
            Some(Vec3::new(1.0, 0.0, 0.0)),
            None,
            None,
            &mut out,
        );
        apply_element_to_entity(
            &mut world,
            &mut state,
            earth,
            ElementType::Grass,
            Some(Vec3::new(2.0, 0.0, 0.0)),
            None,
            None,
            &mut out,
        );
        assert_eq!(world.get_comp::<ElementalComp>(earth).unwrap().sown_count, 2);
    }

    #[test]
    fn fire_diffuse_leaps_downwind_across_gap_and_ignites_grass() {
        let mut world = test_world();
        let mut state = ElementalRuntimeState::new();

        let fire = spawn_elem(
            &mut world,
            "Brazier",
            Vec3::new(0.0, 0.0, 0.0),
            ElementalComp::preset(ElementType::Fire).with_solidified(true),
        );
        // Far grass across a 4.5m gap downwind (+X) — beyond normal 2.2m radial spread!
        let far_grass = spawn_elem(
            &mut world,
            "DownwindGrass",
            Vec3::new(4.5, 0.0, 0.0),
            ElementalComp::preset(ElementType::Grass),
        );
        init_elemental_world_for_play(&mut world, &mut state);

        let mut out = ElementalStepOutput::default();
        let r = apply_element_to_entity(
            &mut world,
            &mut state,
            fire,
            ElementType::Wind,
            None,
            None,
            Some(Vec3::X),
            &mut out,
        );
        assert_eq!(r, ReactionKind::Diffuse);
        assert!(!state.projectiles.is_empty(), "Diffuse must launch downwind ember projectiles");

        // Advance simulation so the leaping ember crosses the gap and ignites far_grass!
        for _ in 0..90 {
            let _ = step_elemental_world(
                &mut world,
                &mut state,
                1.0 / 60.0,
                Vec3::ZERO,
                |_, _, _, _, _| None,
            );
        }
        assert!(
            world.get_comp::<ElementalComp>(far_grass).unwrap().is_actively_burning(),
            "Downwind grass across the gap must be ignited by Diffuse leap ember!"
        );
    }

    #[test]
    fn element_skill_config_roundtrips_ron_with_neutral_defaults() {
        let empty = ElementSkillConfig::default();
        assert_eq!(empty.profile_for(ElementType::Fire).shape, ProjectileShapeKind::Sphere);
        assert_eq!(empty.profile_for(ElementType::Fire).motion, ProjectileMotionStyle::Ballistic);

        let src = r#"(
            projectiles: {
                fire: (
                    shape: flame_tongue,
                    motion: flame_flicker,
                    spread_pattern: cone,
                    speed_mul: 1.1,
                    gravity_mul: 0.45,
                    emissive_intensity: 2.0,
                ),
                lightning: (
                    shape: zig_zag_bolt,
                    motion: electric_crackle,
                    spread_pattern: tight_beam,
                    speed_mul: 1.7,
                ),
            },
            dip_feedback: (
                enabled: true,
                orb_count: 6,
                duration_sec: 0.22,
                orb_radius: 0.08,
                emissive_intensity: 1.8,
            ),
        )"#;
        let cfg = ElementSkillConfig::from_ron_str(src).expect("valid element_skills.ron");
        assert_eq!(cfg.profile_for(ElementType::Fire).shape, ProjectileShapeKind::FlameTongue);
        assert_eq!(cfg.profile_for(ElementType::Lightning).motion, ProjectileMotionStyle::ElectricCrackle);
        assert_eq!(cfg.profile_for(ElementType::Lightning).spread_pattern, ProjectileSpreadPattern::TightBeam);
        // Unlisted elements cleanly fall back to neutral engine default
        assert_eq!(cfg.profile_for(ElementType::Water).shape, ProjectileShapeKind::Sphere);
        assert_eq!(cfg.dip_feedback.orb_count, 6);
    }

    #[test]
    fn ambient_wind_cannot_be_dipped_but_wind_carrier_ribbon_or_bell_can() {
        let mut world = test_world();
        let mut state = ElementalRuntimeState::new();
        let caster = world.spawn_blueprint(
            EntityBlueprint {
                name: "Caster".into(),
                active: true,
                ..Default::default()
            }
            .with_comp("element_brush", &ElementBrushComp::default())
            .with_comp("ability_system", &AbilitySystemComp::default()),
        );
        // Raw ambient wind node (NOT a tangible wind carrier!)
        let air_wind = spawn_elem(
            &mut world,
            "AmbientWindAir",
            Vec3::new(1.0, 1.0, 0.0),
            ElementalComp::preset(ElementType::Wind),
        );
        // Tangible Wind-Carrier ribbon/bell!
        let ribbon = spawn_elem(
            &mut world,
            "WindRibbon",
            Vec3::new(2.0, 1.0, 0.0),
            ElementalComp::preset(ElementType::Wind).with_wind_carrier(true),
        );
        init_elemental_world_for_play(&mut world, &mut state);

        let mut out = ElementalStepOutput::default();
        let r_air = brush_dip(&mut world, &mut state, caster, air_wind, None, &mut out);
        assert!(!r_air.dipped, "Ambient wind volume must NOT be dippable directly");

        let r_ribbon = brush_dip(&mut world, &mut state, caster, ribbon, None, &mut out);
        assert!(r_ribbon.dipped, "Tangible Wind-Carrier ribbon/bell MUST be dippable");
        assert_eq!(r_ribbon.element, ElementType::Wind);
    }

    #[test]
    fn reaction_spec_controls_gas_effect_presentation_tag_gates_and_matrix_overrides() {
        let mut world = test_world();
        let mut state = ElementalRuntimeState::new();

        // Combat entity with Health + Fire element (solidified so it survives explosion for GAS HP check)
        let boss = world.spawn_blueprint(
            EntityBlueprint {
                name: "BossBrazier".into(),
                transform: Transform {
                    pos: [0.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "elemental",
                &ElementalComp::preset(ElementType::Fire).with_solidified(true),
            )
            .with_comp("ability_system", &AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
        );
        // Nearby bystander with ASC to verify AoE GAS damage
        let ally = world.spawn_blueprint(
            EntityBlueprint {
                name: "NearbyDummy".into(),
                transform: Transform {
                    pos: [2.0, 0.0, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp("ability_system", &AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
        );
        init_elemental_world_for_play(&mut world, &mut state);

        // Author custom ReactionSpec for Explode + custom matrix override (Water + Ice -> Freeze)
        let mut cfg = ElementSkillConfig::default();
        cfg.set_matrix_override(ElementType::Water, ElementType::Ice, ReactionKind::Freeze);
        assert_eq!(
            cfg.resolve_matrix(ElementType::Water, ElementType::Ice),
            ReactionKind::Freeze
        );
        {
            let exp = cfg.reaction_spec_mut(ReactionKind::Explode);
            exp.gas_effect_enabled = true;
            exp.gas_attribute = "Health".into();
            exp.gas_magnitude = -40.0;
            exp.gas_apply_aoe = true;
            exp.gas_aoe_radius = 4.0;
            exp.vfx_recipe = "blast_fireball".into();
            exp.audio_event = "Play_Elem_Explode".into();
            exp.camera_shake_amp = 0.32;
            exp.blocked_tags = vec!["State.Immune.Explode".into()];
            exp.script_hook_tag = "Hook.BossExplode".into();
        }
        let ron_text = cfg.to_ron_pretty().expect("serialize ElementSkillConfig");
        let parsed = ElementSkillConfig::from_ron_str(&ron_text).expect("roundtrip RON");
        assert_eq!(parsed, cfg);
        state.skill_config = parsed;

        // 1. Blocked tag gate prevents reaction cleanly
        world
            .get_comp_mut::<AbilitySystemComp>(boss)
            .unwrap()
            .add_loose_tag(&GameplayTag::new("State.Immune.Explode"));
        let mut out_blocked = ElementalStepOutput::default();
        let r_blocked = apply_element_to_entity(
            &mut world,
            &mut state,
            boss,
            ElementType::Lightning,
            None,
            None,
            None,
            &mut out_blocked,
        );
        assert_eq!(r_blocked, ReactionKind::None);
        assert!((world.get_comp::<AbilitySystemComp>(boss).unwrap().attributes.get_current("Health").unwrap() - 100.0).abs() < 1e-3);

        // 2. Remove blocked tag -> full GAS + VFX + Arcs + Debris + Blast + Audio + Shake fire!
        world
            .get_comp_mut::<AbilitySystemComp>(boss)
            .unwrap()
            .remove_loose_tag(&GameplayTag::new("State.Immune.Explode"));
        let mut out = ElementalStepOutput::default();
        let r = apply_element_to_entity(
            &mut world,
            &mut state,
            boss,
            ElementType::Lightning,
            None,
            None,
            None,
            &mut out,
        );
        assert_eq!(r, ReactionKind::Explode);
        assert!((world.get_comp::<AbilitySystemComp>(boss).unwrap().attributes.get_current("Health").unwrap() - 60.0).abs() < 1e-3);
        assert!((world.get_comp::<AbilitySystemComp>(ally).unwrap().attributes.get_current("Health").unwrap() - 60.0).abs() < 1e-3);
        assert_eq!(out.vfx_cues.len(), 1);
        assert_eq!(out.vfx_cues[0].recipe, "blast_fireball");
        assert!(!out.lightning_arcs.is_empty());
        assert!(!out.debris_bursts.is_empty());
        assert!(!out.blast_impulses.is_empty());
        assert_eq!(out.audio_cues.len(), 1);
        assert_eq!(out.audio_cues[0].event, "Play_Elem_Explode");
        assert_eq!(out.camera_shakes.len(), 1);
        assert!((out.camera_shakes[0].amplitude - 0.32).abs() < 1e-4);
        assert_eq!(state.reaction_counts.get(&ReactionKind::Explode).copied(), Some(1));
        assert!(out.reactions[0].presentation_summary.contains("VFX:blast_fireball"));
        assert!(out.reactions[0].presentation_summary.contains("Hook:Hook.BossExplode"));

        // 3. Preview helper triggers presentation directly even with no target entity
        let mut prev_out = ElementalStepOutput::default();
        let pr = trigger_reaction_preview(
            &mut world,
            &mut state,
            ReactionKind::Conduct,
            None,
            Vec3::new(1.0, 0.5, 1.0),
            &mut prev_out,
        );
        assert_eq!(pr, ReactionKind::Conduct);
        assert_eq!(prev_out.vfx_cues.len(), 1);
        assert!(!prev_out.lightning_arcs.is_empty());
    }
}
