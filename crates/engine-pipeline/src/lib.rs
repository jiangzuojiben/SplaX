//! `engine-pipeline`: Agent-Native 3D Modeling Workflow Harness, Requirement Locks,
//! Human-Agent Co-Authoring Spatial Pins, Best-of-K Selection, and 3-Tier Procedural Memory.
//!
//! Pure Rust & WASM-compatible (`no wgpu`, `no winit`, `no egui`).

pub mod memory;
pub mod monitor;
pub mod session;
pub mod spec;
pub mod trajectory;

pub use memory::{
    DiagnosticLesson, MemorySearchResult, ModelingRecipe, append_lesson, builtin_seed_lessons,
    ensure_lessons_seeded, list_recipes, load_lessons, save_recipe, search_memory,
};
pub use monitor::{
    AgentCallEvent, AgentCallSource, CallStatus, HarnessMonitor, HarnessMonitorStats,
    classify_error_status, summarize_json_compact,
};
pub use session::{
    CandidateBranch, HarnessSession, PipelineSession, RegressionGuardOutcome, StageSnapshot,
};
pub use spec::{
    ContractPredicate, FeatureContract, HarnessSpec, ModelingRequirement, ModelingSpec,
    PipelineStage, RequirementStatus, SpatialPinNote,
};
pub use trajectory::{
    append_trajectory_event, checkpoint_scene_path, checkpoints_dir, list_checkpoint_names,
    load_checkpoint_scene, load_trajectory_events, save_checkpoint_scene, trajectory_path,
};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::world::EntityBlueprint;
    use engine_scene::verifier::{VerificationReport, VerifyCheckKind, VerifyIssue, VerifySeverity};

    fn make_report(score: f32, err_entity: Option<u64>) -> VerificationReport {
        let issues = match err_entity {
            Some(eid) => vec![VerifyIssue {
                kind: VerifyCheckKind::Support,
                severity: VerifySeverity::Error,
                entity_ids: vec![eid],
                entity_names: vec![format!("E{eid}")],
                metric: 0.5,
                diagnosis: "Entity floating".into(),
                suggested_fix: "GroundSnap".into(),
            }],
            None => Vec::new(),
        };
        let error_count = issues.len();
        VerificationReport {
            passed: error_count == 0,
            score,
            total_entities: 4,
            visual_entities: 3,
            total_splats: 1200,
            error_count,
            warning_count: 0,
            issues,
            summary: format!("score={score:.1}"),
        }
    }

    #[test]
    fn pipeline_stage_progression_lock_guard_best_of_k_and_pins() {
        let mut sess = PipelineSession::new("test_courtyard_01", "Build Mediterranean stone courtyard");
        assert_eq!(sess.current_stage, PipelineStage::Intake);
        sess.add_requirement("req_arch", "Hero stone arch grounded on plaza", vec![10]);
        assert_eq!(sess.advance_stage(None), PipelineStage::Blockout);
        assert_eq!(sess.advance_stage(Some(PipelineStage::VerifyPolish)), PipelineStage::VerifyPolish);

        // Lock hero arch entity #10 and lock requirement `req_arch`
        assert!(sess.lock_entity(10));
        assert!(sess.is_entity_locked(10));
        assert!(sess.set_requirement_status("req_arch", RequirementStatus::Locked));

        // Clean verification establishes best checkpoint at score 96.0
        let g1 = sess.record_verification_and_guard(
            "ckpt_clean_v1",
            make_report(96.0, None),
            Some("renders/v1.png".into()),
            "Clean layout",
            5.0,
        );
        assert!(!g1.regressed);
        assert_eq!(sess.best_verified_checkpoint.as_deref(), Some("ckpt_clean_v1"));

        // Regression on locked entity #10 triggers anti-regression guard & recommends rollback
        let g2 = sess.record_verification_and_guard(
            "ckpt_bad_v2",
            make_report(72.0, Some(10)),
            None,
            "Accidental shift",
            5.0,
        );
        assert!(g2.regressed);
        assert_eq!(g2.violated_locked_entities, vec![10]);
        assert_eq!(g2.violated_locked_requirements, vec!["req_arch".to_string()]);
        assert_eq!(g2.recommended_rollback_checkpoint.as_deref(), Some("ckpt_clean_v1"));

        // Human spatial pin note workflow
        let pin = sess.add_spatial_pin([2.5, 3.0, -1.0], Some(10), Some("HeroArch".into()), "Add moss decal near keystone");
        assert_eq!(pin.id, 1);
        assert!(!sess.spec.human_pins[0].resolved);
        assert!(sess.resolve_spatial_pin(1, true));
        assert!(sess.spec.human_pins[0].resolved);

        // Best-of-K candidate branch selection picks passed + highest score
        sess.record_branch("cand_a", "ckpt_clean_v1", 98.0, false, None, "High score but 1 error");
        sess.record_branch("cand_b", "ckpt_clean_v1", 92.5, true, Some("b.png".into()), "Passed clean");
        sess.record_branch("cand_c", "ckpt_clean_v1", 97.0, true, Some("c.png".into()), "Best overall");
        let winner = sess.select_best_branch().expect("winner");
        assert_eq!(winner.name, "cand_c");
        assert!(winner.selected);
    }

    #[test]
    fn session_and_memory_roundtrip_on_disk() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_pipeline_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);

        let mut sess = PipelineSession::new("run_disk_01", "Hero lantern prop");
        sess.lock_entity(42);
        let saved = sess.save_to_workspace(&tmp, true).expect("save session");
        assert!(saved.exists());

        let loaded = PipelineSession::load_active(&tmp)
            .expect("load active")
            .expect("some active");
        assert_eq!(loaded.spec.run_id, "run_disk_01");
        assert!(loaded.is_entity_locked(42));

        // Memory recipes & lessons roundtrip + search
        let recipe = ModelingRecipe {
            id: "Stone Lantern".into(),
            name: "Stone Lantern".into(),
            tags: vec!["prop".into(), "lantern".into(), "stone".into()],
            summary: "Carved Japanese stone garden lantern with warm emissive core".into(),
            entities: vec![EntityBlueprint {
                name: "StoneLantern".into(),
                ..Default::default()
            }],
            constraints: Vec::new(),
            verified_score: 98.5,
            created_at_secs: 1,
        };
        save_recipe(&tmp, recipe).expect("save recipe");
        append_lesson(
            &tmp,
            &DiagnosticLesson {
                id: "custom_lantern_tip".into(),
                symptom: "Lantern glow clips white in bloom".into(),
                check_kind: None,
                root_cause: "Emissive intensity too high".into(),
                fix_strategy: "Keep lantern emissive <= 2.2 with warm amber tint".into(),
                tags: vec!["lantern".into(), "bloom".into()],
            },
        )
        .expect("append lesson");

        let hit = search_memory(&tmp, "lantern", 5).expect("search memory");
        assert_eq!(hit.recipes.len(), 1);
        assert_eq!(hit.recipes[0].id, "stone_lantern");
        assert!(hit.lessons.iter().any(|l| l.id == "custom_lantern_tip"));

        let floating_hit = search_memory(&tmp, "floating support", 5).expect("search seed lessons");
        assert!(floating_hit.lessons.iter().any(|l| l.id == "seed_floating_prop"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn harness_monitor_trajectory_contracts_and_durable_checkpoints() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_harness_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);

        let mut sess = HarnessSession::new("harness_run_01", "Build hero gate with verified contracts");
        sess.add_contract(
            "c_arch_exists",
            "HeroGate entity must exist",
            ContractPredicate::EntityExists { name: "HeroGate".into() },
        );
        sess.add_contract(
            "c_score",
            "Scene score >= 90",
            ContractPredicate::VerifyScoreAtLeast { min_score: 90.0 },
        );

        let mut world = engine_ecs::world::GameWorld::default();
        assert_eq!(sess.evaluate_contracts(&world, Some(&make_report(85.0, Some(1))), None, None, None), 0);
        assert_eq!(sess.spec.requirements[0].status, RequirementStatus::Pending);

        world.spawn_blueprint(EntityBlueprint {
            name: "HeroGate".into(),
            ..Default::default()
        });
        assert_eq!(sess.evaluate_contracts(&world, Some(&make_report(95.0, None)), None, None, None), 2);
        assert_eq!(sess.spec.requirements[0].status, RequirementStatus::Verified);
        assert_eq!(sess.spec.requirements[1].status, RequirementStatus::Verified);

        // Monitor + Event-Sourced Trajectory roundtrip
        let mut mon = HarnessMonitor::new(64);
        let ev1 = mon.record(AgentCallEvent {
            seq: 0,
            timestamp_secs: 100,
            corr_id: "rpc-1".into(),
            source: AgentCallSource::Ptc,
            tool_name: "splax_ptc_luau".into(),
            access_mode: engine_command::ToolAccessMode::ScriptExec,
            scope: engine_command::CapabilityScope::FullControl,
            dry_run: false,
            duration_ms: 14,
            status: CallStatus::Ok,
            args_summary: "spawn HeroGate".into(),
            result_summary: "spawned #1".into(),
            affected_entities: vec![1],
            diagnostic: None,
        });
        append_trajectory_event(&tmp, &sess.spec.run_id, &ev1).expect("append trajectory");
        let loaded = load_trajectory_events(&tmp, &sess.spec.run_id, 20).expect("load trajectory");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].tool_name, "splax_ptc_luau");
        assert_eq!(mon.stats().ptc_calls, 1);

        // Durable checkpoint SceneDoc save/load
        let doc = engine_scene::scene_doc::SceneDoc::from_world(&world);
        save_checkpoint_scene(&tmp, &sess.spec.run_id, "clean_v1", &doc).expect("save ckpt");
        assert_eq!(list_checkpoint_names(&tmp, &sess.spec.run_id), vec!["clean_v1"]);
        let restored = load_checkpoint_scene(&tmp, &sess.spec.run_id, "clean_v1").expect("load ckpt");
        assert_eq!(restored.entities.len(), 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
