//! `engine-pipeline`: Agent-Native 3D Modeling Workflow Harness, Requirement Locks,
//! Human-Agent Co-Authoring Spatial Pins, Best-of-K Selection, and 3-Tier Procedural Memory.
//!
//! Pure Rust & WASM-compatible (`no wgpu`, `no winit`, `no egui`).

pub mod color_look;
pub mod light_rig;
pub mod memory;
pub mod monitor;
pub mod session;
pub mod spec;
pub mod trajectory;
pub mod workflow;

pub use color_look::{
    ShowLookPreset, build_apply_color_look_command, color_looks_dir,
    extract_color_look_from_settings, list_color_looks, load_color_look, save_color_look,
};
pub use light_rig::{
    MasterLightRigPreset, build_apply_light_rig_commands, extract_light_rig_from_world,
    light_rigs_dir, list_light_rigs, load_light_rig, save_light_rig,
};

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
pub use workflow::{
    ArtifactKind, ArtifactRequirement, GateEvalContext, HarnessProvidersFile, ImageGenProvider,
    ImageGenProviderKind, NodeGateRule, NodeStatus, ReworkTicket, ReworkTrigger,
    WorkflowArtifact, WorkflowAuditEntry, WorkflowAuditKind, WorkflowDefinition, WorkflowEdgeDef,
    WorkflowEdgeKind, WorkflowNodeDef, WorkflowNodeKind, WorkflowNodeState, WorkflowRun,
    WorkflowTransitionOutcome, builtin_color_grading_di_template,
    builtin_gameplay_feature_template, builtin_lighting_cinematic_template,
    builtin_modeling_strict_template, builtin_workflow_templates, discover_workflow_templates, find_workflow_template,
    load_providers_config, providers_config_path, run_artifacts_dir, save_providers_config,
    save_workflow_template, workflows_dir,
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
            authored_entities: 4,
            prefab_instances_expanded: 0,
            unique_splat_assets: 3,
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

    #[test]
    fn strict_modeling_workflow_gates_auto_rework_override_and_custom_templates() {
        use engine_command::CapabilityScope;
        let tmp = std::env::temp_dir().join(format!(
            "splax_workflow_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);

        // 1. Initialize strict Modeling Workflow (Design -> Reference -> Modeling -> Verify -> Finalize)
        let mut sess = HarnessSession::new_with_workflow(
            "wf_model_01",
            "Hero stylized stone archway",
            builtin_modeling_strict_template(),
        );
        // At `design`, scope is strictly ReadOnly
        assert_eq!(sess.effective_scope(CapabilityScope::FullControl), CapabilityScope::ReadOnly);

        // Cannot advance `design` without >= 1 requirement
        let out_block_design = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        assert!(matches!(out_block_design, WorkflowTransitionOutcome::Blocked { .. }));

        // Add requirement -> advance `design` -> `reference`
        sess.add_requirement("req_arch", "Stone archway grounded on plaza", vec![]);
        let out_ref = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        assert!(matches!(
            out_ref,
            WorkflowTransitionOutcome::Advanced { ref to_node, .. } if to_node.as_deref() == Some("reference")
        ));
        // Still ReadOnly during `reference`!
        assert_eq!(sess.effective_scope(CapabilityScope::FullControl), CapabilityScope::ReadOnly);

        // Cannot advance `reference` without ReferenceImage + Human approval
        let out_block_ref = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        assert!(matches!(out_block_ref, WorkflowTransitionOutcome::Blocked { .. }));

        // Attach ReferenceImage, still blocked until Human approves
        sess.workflow
            .as_mut()
            .unwrap()
            .attach_artifact(
                Some("reference"),
                ArtifactKind::ReferenceImage,
                "Arch Concept Front",
                Some("refs/arch_front.png".into()),
                None,
                "human",
            )
            .expect("attach ref");
        let out_need_approve = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        assert!(matches!(out_need_approve, WorkflowTransitionOutcome::Blocked { .. }));
        assert_eq!(
            sess.workflow.as_ref().unwrap().current_state().unwrap().status,
            NodeStatus::AwaitingApproval
        );

        // Approve reference -> unlocks `modeling` with FullControl!
        sess.workflow
            .as_mut()
            .unwrap()
            .approve_node(Some("reference"), true, "director", Some("Approved silhouette"))
            .expect("approve");
        let out_model = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "director",
            ..Default::default()
        });
        assert!(matches!(
            out_model,
            WorkflowTransitionOutcome::Advanced { ref to_node, .. } if to_node.as_deref() == Some("modeling")
        ));
        assert_eq!(sess.effective_scope(CapabilityScope::FullControl), CapabilityScope::FullControl);

        // Advance `modeling` -> `verify`
        let out_verify = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        assert!(matches!(
            out_verify,
            WorkflowTransitionOutcome::Advanced { ref to_node, .. } if to_node.as_deref() == Some("verify")
        ));

        // Verification FAILS -> MUST auto-rework back to `modeling` with ReworkTicket!
        let bad_rep = make_report(68.0, Some(10));
        let out_rework = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            verification_report: Some(&bad_rep),
            actor: "verifier",
            ..Default::default()
        });
        assert!(matches!(
            out_rework,
            WorkflowTransitionOutcome::ReworkTriggered { ref to_node, cycle: 1, .. } if to_node == "modeling"
        ));
        assert_eq!(sess.workflow.as_ref().unwrap().current_node_id, "modeling");
        assert_eq!(sess.workflow.as_ref().unwrap().active_rework_tickets().len(), 1);
        assert_eq!(sess.effective_scope(CapabilityScope::FullControl), CapabilityScope::FullControl);

        // Re-submit `modeling` -> `verify`, now PASS -> `finalize`!
        let _ = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        let good_rep = make_report(95.0, None);
        let out_pass = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            verification_report: Some(&good_rep),
            actor: "verifier",
            ..Default::default()
        });
        assert!(matches!(
            out_pass,
            WorkflowTransitionOutcome::Advanced { ref to_node, .. } if to_node.as_deref() == Some("finalize")
        ));
        assert!(sess.workflow.as_ref().unwrap().active_rework_tickets().is_empty());

        // Manual Human Rework back to `reference` & Audited Admin Override
        let human_ticket = sess
            .workflow
            .as_mut()
            .unwrap()
            .manual_rework("reference", "Art direction changed to desert sandstone", "director")
            .expect("manual rework");
        assert_eq!(human_ticket.to_node, "reference");
        assert_eq!(sess.workflow.as_ref().unwrap().current_node_id, "reference");
        assert!(
            sess.workflow
                .as_mut()
                .unwrap()
                .admin_override_advance("modeling", "   ", "director")
                .is_err(),
            "Empty override reason must be rejected"
        );
        let ov = sess
            .workflow
            .as_mut()
            .unwrap()
            .admin_override_advance("modeling", "Reuse approved sandstone palette", "director")
            .expect("override with reason");
        assert_eq!(ov.kind, WorkflowAuditKind::AdminOverride);

        // Save & reload session with workflow intact
        sess.save_to_workspace(&tmp, true).expect("save workflow session");
        let loaded = HarnessSession::load_active(&tmp).expect("load").expect("active");
        assert_eq!(loaded.workflow.as_ref().unwrap().template_id, "modeling_strict");
        assert_eq!(loaded.workflow.as_ref().unwrap().current_node_id, "modeling");

        // Custom extensible workflow template discovery from `.splax/workflows/*.workflow.json`
        let mut custom = builtin_gameplay_feature_template();
        custom.id = "custom_vfx_pipeline".into();
        custom.name = "Custom VFX Lookdev".into();
        let tpl_path = save_workflow_template(&tmp, &custom).expect("save custom template");
        assert!(tpl_path.exists());
        let templates = discover_workflow_templates(&tmp);
        assert!(templates.iter().any(|t| t.id == "modeling_strict"));
        assert!(templates.iter().any(|t| t.id == "lighting_cinematic"));
        assert!(templates.iter().any(|t| t.id == "gameplay_feature"));
        assert!(templates.iter().any(|t| t.id == "custom_vfx_pipeline"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lighting_cinematic_workflow_and_master_light_rig_roundtrip() {
        use engine_command::CapabilityScope;
        let tmp = std::env::temp_dir().join(format!(
            "splax_lighting_wf_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);

        let mut sess = HarnessSession::new_with_workflow(
            "wf_light_01",
            "Dusk courtyard cinematic lighting",
            builtin_lighting_cinematic_template(),
        );
        sess.add_requirement("lgt_1", "Hero archway separates cleanly from dusk sky", vec![]);
        // Stage 1: color_script -> ReadOnly
        assert_eq!(sess.effective_scope(CapabilityScope::FullControl), CapabilityScope::ReadOnly);
        sess.workflow
            .as_mut()
            .unwrap()
            .attach_artifact(
                Some("color_script"),
                ArtifactKind::ColorScript,
                "Dusk Color Script",
                Some("refs/dusk_script.png".into()),
                None,
                "director",
            )
            .unwrap();
        sess.workflow
            .as_mut()
            .unwrap()
            .approve_node(Some("color_script"), true, "director", None)
            .unwrap();
        let out_s2 = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "director",
            ..Default::default()
        });
        assert!(matches!(
            out_s2,
            WorkflowTransitionOutcome::Advanced { ref to_node, .. } if to_node.as_deref() == Some("baseline_lookdev")
        ));
        // Stage 2: baseline_lookdev -> LightingAuthor (Geometry Protected!)
        assert_eq!(
            sess.effective_scope(CapabilityScope::FullControl),
            CapabilityScope::LightingAuthor
        );
        sess.workflow
            .as_mut()
            .unwrap()
            .attach_artifact(
                Some("baseline_lookdev"),
                ArtifactKind::ViewportCapture,
                "Before Baseline",
                Some("before.png".into()),
                None,
                "harness",
            )
            .unwrap();
        let _ = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        assert_eq!(sess.workflow.as_ref().unwrap().current_node_id, "master_key");

        // Stage 3: master_key blocks without ClayPass!
        let blk_clay = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        assert!(matches!(blk_clay, WorkflowTransitionOutcome::Blocked { .. }));
        sess.workflow
            .as_mut()
            .unwrap()
            .attach_artifact(
                Some("master_key"),
                ArtifactKind::ClayPass,
                "LightingOnly Pass",
                Some("clay.png".into()),
                None,
                "agent",
            )
            .unwrap();
        let _ = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        assert_eq!(sess.workflow.as_ref().unwrap().current_node_id, "atmosphere_grading");

        // Submit -> verify_dailies
        let _ = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        assert_eq!(sess.workflow.as_ref().unwrap().current_node_id, "verify_dailies");

        // Hard Lighting QC FAILS -> auto rework back to `master_key`!
        let issues = vec!["18% Grey Ball clipped white".to_string()];
        let out_rw = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            lighting_qc_passed: Some(false),
            lighting_qc_issues: &issues,
            actor: "lighting_qc",
            ..Default::default()
        });
        assert!(matches!(
            out_rw,
            WorkflowTransitionOutcome::ReworkTriggered { ref to_node, .. } if to_node == "master_key"
        ));

        // Re-submit back to verify_dailies, now hard QC PASSES -> awaits human Dailies approval
        let _ = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        let _ = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "agent",
            ..Default::default()
        });
        let out_wait = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            lighting_qc_passed: Some(true),
            actor: "lighting_qc",
            ..Default::default()
        });
        assert!(matches!(out_wait, WorkflowTransitionOutcome::Blocked { .. }));
        assert_eq!(
            sess.workflow.as_ref().unwrap().current_state().unwrap().status,
            NodeStatus::AwaitingApproval
        );

        // Human approves Dailies -> finalize_rig!
        sess.workflow
            .as_mut()
            .unwrap()
            .approve_node(Some("verify_dailies"), true, "director", Some("Great dusk contrast"))
            .unwrap();
        let out_fin = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            lighting_qc_passed: Some(true),
            actor: "director",
            ..Default::default()
        });
        assert!(matches!(
            out_fin,
            WorkflowTransitionOutcome::Advanced { ref to_node, .. } if to_node.as_deref() == Some("finalize_rig")
        ));

        // Finalize blocks while Lookdev probes remain!
        let blk_probe = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            lookdev_probes_present: Some(2),
            actor: "director",
            ..Default::default()
        });
        assert!(matches!(blk_probe, WorkflowTransitionOutcome::Blocked { .. }));

        // Once removed -> completes cleanly!
        let out_done = sess.workflow.as_mut().unwrap().evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            lookdev_probes_present: Some(0),
            actor: "director",
            ..Default::default()
        });
        assert!(matches!(
            out_done,
            WorkflowTransitionOutcome::Advanced { completed: true, .. }
        ));

        // MasterLightRigPreset extract / save / load / apply commands roundtrip
        let mut world = engine_ecs::world::GameWorld::default();
        let mut lcomps = std::collections::BTreeMap::new();
        lcomps.insert("point_light".into(), serde_json::json!({ "intensity": 5.0 }));
        world.spawn_blueprint(EntityBlueprint {
            name: "LGT_Key_Main".into(),
            components: lcomps,
            ..Default::default()
        });
        let settings = engine_render_config::render_settings::RenderSettings::default();
        let rig = extract_light_rig_from_world(&world, &settings, "dusk_master", "Dusk Master", "Warm key + cool sky", vec!["dusk".into()]);
        assert_eq!(rig.lights.len(), 1);
        save_light_rig(&tmp, &rig).expect("save light rig");
        let loaded = load_light_rig(&tmp, "dusk_master").expect("load light rig");
        assert_eq!(loaded.lights.len(), 1);
        assert_eq!(list_light_rigs(&tmp).len(), 1);
        let cmds = build_apply_light_rig_commands(&world, &loaded);
        assert!(cmds.len() >= 3);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn color_grading_di_workflow_optional_skip_tool_cards_rework_and_show_look_roundtrip() {
        let tmp = std::env::temp_dir().join("splax_color_grading_di_wf_test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let tpl = builtin_color_grading_di_template();
        assert!(tpl.validate().is_ok());
        assert_eq!(tpl.id, "color_grading_di");

        let mut sess = HarnessSession::new_with_workflow(
            "di_grade_01",
            "Warm desert film print grade for courtyard hero shot",
            tpl,
        );
        sess.add_requirement("req_skin", "Preserve natural midtone skin separation", vec![]);

        // Stage 1: Look Brief is ReadOnly + requires Ref Still + human approval
        assert_eq!(
            sess.effective_scope(engine_command::CapabilityScope::FullControl),
            engine_command::CapabilityScope::ReadOnly
        );
        let wf = sess.workflow.as_mut().unwrap();
        wf.attach_artifact(
            Some("look_brief"),
            ArtifactKind::ReferenceImage,
            "Film Reference Still",
            Some("ref_still.png".into()),
            None,
            "colorist",
        )
        .unwrap();
        wf.approve_node(Some("look_brief"), true, "director", None).unwrap();
        let out1 = wf.evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "director",
            ..Default::default()
        });
        assert!(matches!(out1, WorkflowTransitionOutcome::Advanced { .. }));
        assert_eq!(
            sess.effective_scope(engine_command::CapabilityScope::FullControl),
            engine_command::CapabilityScope::GradingAuthor
        );

        // Stage 2: Pipeline Base -> attach Before capture -> Stage 3 Primary Balance
        let wf = sess.workflow.as_mut().unwrap();
        wf.attach_artifact(
            Some("color_pipeline_base"),
            ArtifactKind::ViewportCapture,
            "Before (Ungraded)",
            Some("before.png".into()),
            None,
            "harness",
        )
        .unwrap();
        wf.evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "colorist",
            ..Default::default()
        });
        assert_eq!(wf.current_node_id, "primary_balance");

        // Mandatory node MUST refuse skip_optional_node!
        assert!(wf.skip_optional_node("colorist", None).is_err());

        // Stage 3: Primary Balance requires ScopesSheet -> Stage 4 Creative Look -> Stage 5 Optical Finishing (Optional!)
        wf.attach_artifact(
            Some("primary_balance"),
            ArtifactKind::ScopesSheet,
            "Primary 4-Panel Scopes",
            Some("scopes_primary.png".into()),
            None,
            "colorist",
        )
        .unwrap();
        wf.evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "colorist",
            ..Default::default()
        });
        assert_eq!(wf.current_node_id, "creative_look");

        wf.evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            actor: "colorist",
            ..Default::default()
        });
        assert_eq!(wf.current_node_id, "optical_finishing");

        // Stage 5: Optical Finishing is optional -> skip_optional_node MUST mark Skipped & jump straight to scopes_qc_screening!
        let skipped = wf
            .skip_optional_node("colorist", Some("Clean digital delivery, no halation/grain needed"))
            .expect("optional optical_finishing must be skippable");
        assert!(matches!(skipped, WorkflowTransitionOutcome::Advanced { .. }));
        assert_eq!(wf.node_states["optical_finishing"].status, NodeStatus::Skipped);
        assert_eq!(wf.current_node_id, "scopes_qc_screening");

        // Stage 6: Hard Grading QC failure MUST auto-rework back to primary_balance (without locking ToolCards!)
        let fail_issues = vec!["Single-channel red clipping 24.5% > 18.0%".to_string()];
        let out_fail = wf.evaluate_and_advance(&GateEvalContext {
            goal: &sess.spec.goal,
            requirement_count: sess.spec.requirements.len(),
            grading_qc_passed: Some(false),
            grading_qc_issues: &fail_issues,
            actor: "sensor",
            ..Default::default()
        });
        assert!(matches!(
            out_fail,
            WorkflowTransitionOutcome::ReworkTriggered { ref to_node, .. } if to_node == "primary_balance"
        ));
        assert_eq!(wf.node_states["tool_scopes_deck"].status, NodeStatus::Active);

        // Add & remove dynamic Canvas ToolCard
        let added_id = wf
            .add_tool_card("lookdev_balls", "Lookdev Rig", "Temporary probe control", [1500.0, 445.0])
            .expect("add tool card");
        assert!(wf.template.node(&added_id).is_some());
        wf.remove_tool_card(&added_id).expect("remove tool card");
        assert!(wf.remove_tool_card("primary_balance").is_err());

        // ShowLookPreset save/load/list + GradingAuthor command validation
        let mut settings = engine_render_config::render_settings::RenderSettings::default();
        settings.color.tonemapper = engine_render_config::render_settings::TonemapperKind::AcesFilmic;
        settings.color.custom_lut_uri = "res://assets/luts/film2383.cube".into();
        let look = extract_color_look_from_settings(
            &settings,
            "desert_print_01",
            "Desert Print 01",
            "ACEScg warm look",
            false,
            Some("desert_print_01.cube".into()),
            vec!["warm".into()],
        );
        save_color_look(&tmp, &look).expect("save look");
        let loaded = load_color_look(&tmp, "desert_print_01").expect("load look");
        assert_eq!(loaded.color.custom_lut_uri, "res://assets/luts/film2383.cube");
        assert_eq!(list_color_looks(&tmp).len(), 1);

        let apply_cmd = build_apply_color_look_command(&loaded);
        assert!(
            engine_command::check_command_allowed_in_grading_scope(&apply_cmd, "look.apply").is_ok(),
            "ShowLookPreset apply command MUST be legal under GradingAuthor!"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
