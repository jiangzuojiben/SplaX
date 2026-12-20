//! Headless L1 Material Contact Response Matrix (`engine-contact`).
//!
//! Strictly 0 `engine-ecs`, 0 `wgpu`, 0 `egui`, 0 `mlua`, 0 `engine-script`.
//! Provides open-ended `ContactKind`, dual surface inheritance (dot-notation + explicit `surface_parents`),
//! multi-layer priority `ContactMatrixRegistry` with `Overlay`/`Replace`/`suppress` semantics,
//! and scoped cooldown tracking (`PerEntity`, `PerPair`, `SpatialCell`, `Global`).

pub mod kind;
pub mod registry;
pub mod rule;
pub mod surface;

pub use kind::ContactKind;
pub use registry::{
    ContactMatrixAsset, ContactMatrixLayer, ContactMatrixRegistry, LAYER_ENGINE_DEFAULT,
    LAYER_PROJECT, LAYER_RUNTIME, LAYER_SCENE, MergeMode, PRIORITY_ENGINE_DEFAULT,
    PRIORITY_PROJECT, PRIORITY_RUNTIME, PRIORITY_SCENE, is_reserved_persistent_layer,
};
pub use rule::{
    ContactEvent, ContactMarkDef, ContactMarkTier, ContactResponsePlan, ContactRule, CooldownScope,
    TrailChannelSpec,
};
pub use surface::{
    MAX_SURFACE_INHERITANCE_DEPTH, SurfaceHierarchy, SurfaceMaterialComp, SurfaceProvider,
    SurfaceQueryResult, SurfaceSource, normalize_surface_tag,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn contact_kind_legacy_aliases_custom_and_ron_json_roundtrip() {
        assert_eq!(ContactKind::parse("step"), Some(ContactKind::Footstep));
        assert_eq!(ContactKind::parse("LANDING"), Some(ContactKind::Land));
        assert_eq!(ContactKind::parse("hit"), Some(ContactKind::Impact));
        assert_eq!(ContactKind::parse("slide"), Some(ContactKind::Scrape));
        assert_eq!(ContactKind::parse("cut"), Some(ContactKind::Slash));
        assert_eq!(
            ContactKind::parse("projectile"),
            Some(ContactKind::ProjectileHit)
        );
        assert_eq!(ContactKind::parse("break"), Some(ContactKind::Fracture));
        assert_eq!(ContactKind::parse("blast"), Some(ContactKind::Fracture));
        assert_eq!(ContactKind::parse("chem"), Some(ContactKind::ChemReaction));
        assert_eq!(
            ContactKind::parse("  Snow_Dive "),
            Some(ContactKind::Custom("snow_dive".into()))
        );
        assert_eq!(ContactKind::parse("   "), None);

        // Legacy unquoted RON unit enum identifiers + custom(...) + bare custom identifier
        let legacy_ron = r#"
(
    name: "Legacy",
    rules: [
        (
            surface_a: "metal",
            surface_b: "stone",
            kind: slash,
            min_impulse: 0.5,
            max_impulse: 8.0,
            cooldown_sec: 0.04,
            vfx_recipe: Some("metal_sparks"),
        ),
        (
            surface_a: "*",
            surface_b: "snow",
            kind: custom("snow_dive"),
            audio_event: Some("Play_Snow_Dive"),
        ),
        (
            surface_a: "*",
            surface_b: "ice",
            kind: skid_slide,
            audio_event: Some("Play_Ice_Skid"),
        ),
    ],
)
"#;
        let parsed = ContactMatrixAsset::from_ron(legacy_ron).expect("legacy RON parse");
        assert_eq!(parsed.rules.len(), 3);
        assert_eq!(parsed.rules[0].kind, ContactKind::Slash);
        assert!(parsed.rules[0].symmetric);
        assert!(!parsed.rules[0].suppress);
        assert_eq!(parsed.rules[0].cooldown_scope, CooldownScope::PerEntity);
        assert_eq!(
            parsed.rules[1].kind,
            ContactKind::Custom("snow_dive".into())
        );
        assert_eq!(
            parsed.rules[2].kind,
            ContactKind::Custom("skid_slide".into())
        );

        // RON & JSON roundtrip (plus plain JSON string custom kind deserialization)
        let ron_out = parsed.to_ron_pretty().expect("to ron");
        let reparsed = ContactMatrixAsset::from_ron(&ron_out).expect("reparse ron");
        assert_eq!(parsed, reparsed);

        let json_out = serde_json::to_string(&parsed).expect("to json");
        let reparsed_json: ContactMatrixAsset =
            serde_json::from_str(&json_out).expect("from json");
        assert_eq!(parsed, reparsed_json);

        let plain_json_kind: ContactKind =
            serde_json::from_str("\"snow_dive\"").expect("plain JSON custom kind");
        assert_eq!(plain_json_kind, ContactKind::Custom("snow_dive".into()));
    }

    #[test]
    fn surface_hierarchy_dual_inheritance_priority_and_mixed_cycle_guard() {
        let mut h = SurfaceHierarchy::new();
        h.insert_parent("powder_snow", "snow");
        h.insert_parent("snow", "soft_ground");
        // Explicit parent overrides dot-stripping for `snow.powder`
        h.insert_parent("snow.powder", "fluffy");

        assert_eq!(
            h.expand_chain("powder_snow"),
            vec!["powder_snow", "snow", "soft_ground"]
        );
        assert_eq!(h.ancestor_distance("powder_snow", "powder_snow"), Some(0));
        assert_eq!(h.ancestor_distance("powder_snow", "snow"), Some(1));
        assert_eq!(h.ancestor_distance("powder_snow", "soft_ground"), Some(2));
        assert_eq!(h.ancestor_distance("powder_snow", "stone"), None);

        // Dot-notation falls back when no explicit parent exists, then respects explicit parent
        assert_eq!(
            h.expand_chain("snow.powder.deep"),
            vec!["snow.powder.deep", "snow.powder", "fluffy"]
        );

        // Mixed cycle guard: `a.b` -> `c` -> `a.b` terminates cleanly
        h.insert_parent("a.b", "c");
        h.insert_parent("c", "a.b");
        assert_eq!(h.expand_chain("a.b"), vec!["a.b", "c"]);
        assert_eq!(h.ancestor_distance("a.b", "missing"), None);
    }

    #[test]
    fn legacy_specificity_4_2_1_first_tie_wins_directed_and_audio_switch() {
        let matrix = ContactMatrixAsset {
            name: "SpecTest".into(),
            merge_mode: MergeMode::Overlay,
            surface_parents: BTreeMap::new(),
            rules: vec![
                ContactRule {
                    surface_a: "metal".into(),
                    surface_b: "stone".into(),
                    kind: ContactKind::Slash,
                    audio_event: Some("FirstTie".into()),
                    ..Default::default()
                },
                ContactRule {
                    surface_a: "metal".into(),
                    surface_b: "stone".into(),
                    kind: ContactKind::Slash,
                    audio_event: Some("SecondTie".into()),
                    ..Default::default()
                },
                ContactRule {
                    surface_a: "metal".into(),
                    surface_b: "wood".into(),
                    kind: ContactKind::Slash,
                    symmetric: false,
                    audio_event: Some("DirectedMetalWood".into()),
                    ..Default::default()
                },
                ContactRule {
                    surface_a: "*".into(),
                    surface_b: "wood".into(),
                    kind: ContactKind::Slash,
                    audio_event: Some("WildWood".into()),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        // Tie broken by first rule defined
        let ev_sym = ContactEvent {
            surface_a: "stone".into(),
            surface_b: "metal".into(),
            kind: ContactKind::Slash,
            impulse: 4.0,
            ..Default::default()
        };
        let plan = matrix.resolve(&ev_sym).expect("symmetric match");
        assert_eq!(plan.audio_event.as_deref(), Some("FirstTie"));
        assert_eq!(plan.surface_switch_state, "Metal"); // Driven by surface_b

        // Directed rule matches metal -> wood, but NOT wood -> metal
        let ev_dir = ContactEvent {
            surface_a: "metal".into(),
            surface_b: "wood".into(),
            kind: ContactKind::Slash,
            impulse: 4.0,
            ..Default::default()
        };
        assert_eq!(
            matrix.resolve(&ev_dir).unwrap().audio_event.as_deref(),
            Some("DirectedMetalWood")
        );
        let ev_rev = ContactEvent {
            surface_a: "wood".into(),
            surface_b: "metal".into(),
            kind: ContactKind::Slash,
            impulse: 4.0,
            ..Default::default()
        };
        assert_eq!(
            matrix.resolve(&ev_rev).unwrap().audio_event.as_deref(),
            Some("WildWood")
        );
    }

    #[test]
    fn layered_registry_overlay_suppress_replace_and_runtime_reset() {
        let mut reg = ContactMatrixRegistry::new_with_defaults();
        let base_ver = reg.version();

        // Project layer maps powder_snow -> snow and customizes Land without polluting engine_default
        let mut proj = ContactMatrixAsset {
            name: "SnowProject".into(),
            merge_mode: MergeMode::Overlay,
            surface_parents: BTreeMap::from([("powder_snow".into(), "snow".into())]),
            rules: vec![
                ContactRule {
                    surface_a: "*".into(),
                    surface_b: "snow".into(),
                    kind: ContactKind::Land,
                    min_impulse: 1.0,
                    vfx_recipe: None,
                    contact_mark: None,
                    audio_event: Some("Play_Land_Snow".into()),
                    rumble: Some([0.2, 0.16, 0.08]),
                    ..Default::default()
                },
                ContactRule {
                    surface_a: "*".into(),
                    surface_b: "powder_snow".into(),
                    kind: ContactKind::Footstep,
                    suppress: true,
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        reg.mount_layer(LAYER_PROJECT, PRIORITY_PROJECT, false, proj.clone());
        assert!(reg.version() > base_ver);

        // `powder_snow` inherits `snow` for Land and overrides engine default `* x *`
        let land_ev = ContactEvent {
            surface_a: "fur".into(),
            surface_b: "powder_snow".into(),
            kind: ContactKind::Land,
            impulse: 4.0,
            ..Default::default()
        };
        let land_plan = reg.resolve(&land_ev).expect("snow land match");
        assert_eq!(land_plan.matched_layer, LAYER_PROJECT);
        assert_eq!(land_plan.audio_event.as_deref(), Some("Play_Land_Snow"));
        assert!(land_plan.vfx_recipe.is_none());

        // `suppress: true` on `* x powder_snow` Footstep silences engine default `* x *` Footstep
        let step_ev = ContactEvent {
            surface_a: "fur".into(),
            surface_b: "powder_snow".into(),
            kind: ContactKind::Footstep,
            impulse: 2.0,
            ..Default::default()
        };
        assert!(reg.resolve(&step_ev).is_none());

        // Runtime Replace layer wipes lower layers until reset_runtime()
        proj.merge_mode = MergeMode::Replace;
        proj.rules.clear();
        reg.mount_layer(LAYER_RUNTIME, PRIORITY_RUNTIME, true, proj);
        assert!(reg.resolve(&land_ev).is_none());

        reg.reset_runtime();
        let restored = reg.resolve(&land_ev).expect("restored after runtime reset");
        assert_eq!(restored.audio_event.as_deref(), Some("Play_Land_Snow"));
    }

    #[test]
    fn cooldown_scopes_isolate_per_entity_per_pair_spatial_and_global() {
        let mut reg = ContactMatrixRegistry::new_empty();
        reg.mount_layer(
            LAYER_ENGINE_DEFAULT,
            PRIORITY_ENGINE_DEFAULT,
            false,
            ContactMatrixAsset {
                name: "CD".into(),
                merge_mode: MergeMode::Overlay,
                surface_parents: BTreeMap::new(),
                rules: vec![
                    ContactRule {
                        surface_a: "*".into(),
                        surface_b: "stone".into(),
                        kind: ContactKind::Footstep,
                        cooldown_sec: 0.2,
                        cooldown_scope: CooldownScope::PerEntity,
                        ..Default::default()
                    },
                    ContactRule {
                        surface_a: "*".into(),
                        surface_b: "ice".into(),
                        kind: ContactKind::Custom("snow_dive".into()),
                        cooldown_sec: 0.2,
                        cooldown_scope: CooldownScope::SpatialCell { cell_size: 100 },
                        ..Default::default()
                    },
                    ContactRule {
                        surface_a: "*".into(),
                        surface_b: "metal".into(),
                        kind: ContactKind::Impact,
                        cooldown_sec: 0.2,
                        cooldown_scope: CooldownScope::Global,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        );

        // PerEntity: Entity 1 and Entity 2 do not starve each other
        let ev1 = ContactEvent {
            surface_a: "boot".into(),
            surface_b: "stone".into(),
            kind: ContactKind::Footstep,
            entity_a: Some(1),
            impulse: 3.0,
            ..Default::default()
        };
        let ev2 = ContactEvent {
            entity_a: Some(2),
            ..ev1.clone()
        };
        let p1 = reg.resolve(&ev1).unwrap();
        assert!(reg.check_and_record_cooldown(&p1, &ev1, 1.0));
        assert!(!reg.check_and_record_cooldown(&p1, &ev1, 1.05));
        assert!(reg.check_and_record_cooldown(&p1, &ev2, 1.05));
        assert!(reg.check_and_record_cooldown(&p1, &ev1, 1.25));

        // SpatialCell: same 1m cell blocked, neighboring cell allowed
        let ev_s1 = ContactEvent {
            pos: [0.2, 0.0, 0.2],
            surface_a: "body".into(),
            surface_b: "ice".into(),
            kind: ContactKind::Custom("snow_dive".into()),
            impulse: 3.0,
            ..Default::default()
        };
        let ev_s2 = ContactEvent {
            pos: [1.5, 0.0, 0.2],
            ..ev_s1.clone()
        };
        let ps = reg.resolve(&ev_s1).unwrap();
        assert!(reg.check_and_record_cooldown(&ps, &ev_s1, 2.0));
        assert!(!reg.check_and_record_cooldown(&ps, &ev_s1, 2.1));
        assert!(reg.check_and_record_cooldown(&ps, &ev_s2, 2.1));

        // Global: blocks different entities within cooldown window
        let ev_g1 = ContactEvent {
            surface_a: "sword".into(),
            surface_b: "metal".into(),
            kind: ContactKind::Impact,
            entity_a: Some(10),
            impulse: 3.0,
            ..Default::default()
        };
        let ev_g2 = ContactEvent {
            entity_a: Some(20),
            ..ev_g1.clone()
        };
        let pg = reg.resolve(&ev_g1).unwrap();
        assert!(reg.check_and_record_cooldown(&pg, &ev_g1, 3.0));
        assert!(!reg.check_and_record_cooldown(&pg, &ev_g2, 3.05));
    }

    #[test]
    fn default_registry_is_empty_and_runtime_ops_cannot_mutate_persistent_layers() {
        // M10: Default registry starts empty (zero hardcoded gameplay audio/VFX rules or metallic/trail assumptions)
        let empty = ContactMatrixRegistry::default();
        assert_eq!(empty.total_active_rules(), 0);
        assert!(empty.metallic_fallback().is_none());
        assert_eq!(empty.resolve_trail_channel("water"), TrailChannelSpec::Print);

        // H02: Persistent layers are physically isolated from runtime script mutations
        let mut reg = ContactMatrixRegistry::new_with_defaults();
        let baseline_persistent = reg.persistent_layers().to_vec();
        assert_eq!(reg.total_active_rules(), 7);
        assert_eq!(reg.resolve_trail_channel("water"), TrailChannelSpec::Ripple);
        assert_eq!(reg.resolve_trail_channel("grass"), TrailChannelSpec::Press);
        assert_eq!(reg.metallic_fallback(), Some((0.65, "metal")));

        // Runtime mutations targeting reserved/persistent layers MUST fail cleanly
        assert!(reg.try_unmount_runtime_layer(LAYER_ENGINE_DEFAULT).is_err());
        assert!(reg.try_unmount_runtime_layer(LAYER_PROJECT).is_err());
        assert!(
            reg.try_mount_runtime_layer(
                LAYER_ENGINE_DEFAULT,
                PRIORITY_RUNTIME,
                ContactMatrixAsset::empty("Hijack")
            )
            .is_err()
        );
        assert!(
            reg.try_set_runtime_surface_parent(
                LAYER_ENGINE_DEFAULT,
                PRIORITY_RUNTIME,
                "audit_a",
                "audit_b"
            )
            .is_err()
        );
        assert!(
            reg.try_upsert_runtime_rule(
                LAYER_ENGINE_DEFAULT,
                PRIORITY_RUNTIME,
                ContactRule::default()
            )
            .is_err()
        );

        // Runtime-scoped mutations succeed and disappear cleanly on reset_runtime()
        reg.try_set_runtime_surface_parent("script_overlay", PRIORITY_RUNTIME, "audit_a", "audit_b")
            .unwrap();
        assert_eq!(
            reg.effective_hierarchy().parents.get("audit_a").map(|s| s.as_str()),
            Some("audit_b")
        );
        reg.reset_runtime();
        assert_eq!(reg.persistent_layers(), baseline_persistent.as_slice());
        assert!(reg.effective_hierarchy().parents.get("audit_a").is_none());
        assert_eq!(reg.total_active_rules(), 7);
    }
}
