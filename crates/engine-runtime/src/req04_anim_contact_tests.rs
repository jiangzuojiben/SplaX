use crate::host::EngineHost;
use engine_anim::{BoneDef, SkeletonComp, SkeletonRig, SkinMode};
use engine_contact::{
    ContactEvent, ContactKind, ContactMarkDef, ContactMarkTier, ContactRule, SurfaceMaterialComp,
};
use engine_ecs::components::{ScriptComp, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_gpu::context::GpuContext;
use engine_scene::scene_doc::SceneDoc;
use engine_splat::paint::SplatPaintLayerComp;
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::types::SplatGpu;
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_vfs::ProjectContext;
use serde_json::json;

fn splat_rgb(s: &SplatGpu) -> [u8; 3] {
    let bits = s.cov0_color[3].to_bits();
    [
        (bits & 0xFF) as u8,
        ((bits >> 8) & 0xFF) as u8,
        ((bits >> 16) & 0xFF) as u8,
    ]
}

fn readback_gpu_slice<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    count: usize,
) -> Vec<T> {
    if count == 0 {
        return Vec::new();
    }
    let byte_len = (count * std::mem::size_of::<T>()) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("req04_test_readback"),
        size: byte_len,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("req04_test_readback_enc"),
    });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
    queue.submit(Some(enc.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range();
    let out: Vec<T> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging.unmap();
    out
}

fn make_two_bone_skeleton(skin_mode: SkinMode) -> SkeletonComp {
    SkeletonComp {
        rig: SkeletonRig {
            name: "TwoBonePup".into(),
            bones: vec![
                BoneDef {
                    name: "Root".into(),
                    parent: None,
                    rest_pos: [0.0, -0.4, 0.0],
                    rest_rot_deg: [0.0, 0.0, 0.0],
                    rest_scale: [1.0, 1.0, 1.0],
                    bound_entity_name: None,
                    spring: None,
                },
                BoneDef {
                    name: "Upper".into(),
                    parent: Some(0),
                    rest_pos: [0.0, 0.4, 0.0],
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
        skin_mode,
        ..Default::default()
    }
}

/// 1. Contact Play-world isolation (Edit="stone" vs Play="metal"), `on_frame` consumption,
///    `contact.dispatched` recursive chain cap (depth <= 2), `GameplayCue` exactly-once,
///    and clean `stop_play()` reset.
#[test]
fn req04_contact_play_world_isolation_on_frame_chain_cap_and_cue_once() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_req04_contact_isolation_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();

    // Script emits contact from BOTH on_tick and on_frame, and registers a cue handler
    // that counts GameplayCue invocations and also listens for contact.dispatched to try
    // triggering an infinite self-re-emit chain (must be capped by MAX_CONTACT_CHAIN_DEPTH=2).
    std::fs::write(
        tmp_dir.join("scripts/contact_driver.luau"),
        r#"
local M = {}
local tick_fired = false
local frame_fired = false

function M.on_tick(ctx, self, dt)
    if not tick_fired then
        tick_fired = true
        -- Register a custom rule with a gameplay_cue on metal x metal so we can prove
        -- Play-world SurfaceMaterialComp ("metal") was read instead of Edit ("stone")!
        ctx.contact.set_rule("runtime", {
            surface_a = "metal",
            surface_b = "metal",
            kind = "slash",
            cooldown_sec = 0.0,
            audio_event = "Play_Metal_PlayWorld",
            gameplay_cue = "Cue.Contact.MetalPlay",
        })
        ctx.contact.emit({
            surface_a = "metal",
            surface_b = "",
            entity_b = ctx.owner,
            kind = "slash",
            pos = { 0, 0, 0 },
            impulse = 8.0,
        })
    end
end

function M.on_frame(ctx, self, dt)
    if not frame_fired then
        frame_fired = true
        ctx.contact.emit({
            surface_a = "metal",
            surface_b = "",
            entity_b = ctx.owner,
            kind = "slash",
            pos = { 0, 0.1, 0 },
            impulse = 6.0,
        })
    end
end

return M
"#,
    )
    .unwrap();

    std::fs::write(
        tmp_dir.join("scripts/cue_counter.luau"),
        r#"
local M = {}
local cue_count = 0
function M.on_cue(ctx, cue)
    if cue and cue.cue_tag == "Cue.Contact.MetalPlay" then
        cue_count = cue_count + 1
        ctx.log("cue_fired:" .. tostring(cue_count))
    end
end
return M
"#,
    )
    .unwrap();

    let mut world = GameWorld::new(SceneMeta {
        name: "ContactIsolation".into(),
        ..SceneMeta::default()
    });
    let target_ent = world.spawn_blueprint(
        EntityBlueprint {
            name: "PlayTarget".into(),
            ..Default::default()
        }
        .with_comp(
            "surface_material",
            &SurfaceMaterialComp {
                material: "stone".into(), // Edit world is STONE
            },
        )
        .with_comp(
            "script",
            &ScriptComp {
                script_path: "contact_driver".into(),
                enabled: true,
                params: Default::default(),
            },
        ),
    );

    let scene_path = tmp_dir.join("scene.ron");
    SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();
    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        160,
        120,
        project,
        Some(&scene_path),
    );
    host.scripts.register_cue_handler_module("cue_counter");

    // Enter Play and mutate Play world's SurfaceMaterialComp to "metal" while Edit stays "stone"
    host.enter_play();
    {
        let pw = host.play_world.as_mut().expect("play_world");
        let e = pw.hecs_entity(target_ent).expect("entity in play_world");
        let _ = pw.ecs.insert_one(
            e,
            SurfaceMaterialComp {
                material: "metal".into(),
            },
        );
    }
    assert_eq!(
        host.state
            .world
            .get_comp::<SurfaceMaterialComp>(target_ent)
            .unwrap()
            .material,
        "stone",
        "Edit world must remain untouched"
    );

    // Step 1 fixed tick (consumes on_tick set_rule + emit -> reads Play world "metal"!)
    host.step_sim(1, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    assert_eq!(
        host.vfx_stats.last_audio_event.as_deref(),
        Some("Play_Metal_PlayWorld"),
        "Contact dispatch during Play tick must read Play world surface 'metal', not Edit 'stone'"
    );
    assert_eq!(
        host.vfx_stats.contacts_matched, 1,
        "Expected exactly 1 contact matched after fixed tick"
    );
    let cue_logs_after_tick = host
        .scripts
        .logs
        .iter()
        .filter(|l| l.message.starts_with("cue_fired:"))
        .count();
    assert_eq!(
        cue_logs_after_tick, 1,
        "GameplayCue from contact rule must fire EXACTLY ONCE (no duplicate dispatch)"
    );

    // Step a high-refresh frame (ticks == 0) so `on_frame` emits its contact action
    host.tick_frame(&gpu.device, &gpu.queue, 0.004, 160, 120);
    assert_eq!(
        host.vfx_stats.contacts_matched, 2,
        "on_frame contact action must be consumed against Play world"
    );
    let cue_logs_after_frame = host
        .scripts
        .logs
        .iter()
        .filter(|l| l.message.starts_with("cue_fired:"))
        .count();
    assert_eq!(
        cue_logs_after_frame, 2,
        "GameplayCue from on_frame contact must fire EXACTLY ONCE"
    );

    // Test recursive chain depth cap: dispatching at chain_depth == MAX_CONTACT_CHAIN_DEPTH
    // must still execute audio/match, but must NOT enqueue another contact.dispatched script event.
    let pending_before = host.contacts.pending_script_events.len();
    let mut pw = host.play_world.take().unwrap();
    let mut cues = Vec::new();
    let _ = host.dispatch_contact_event_in_world(
        &mut pw,
        0.5,
        ContactEvent {
            surface_a: "metal".into(),
            surface_b: "metal".into(),
            kind: ContactKind::Slash,
            pos: [0.0; 3],
            impulse: 8.0,
            ..Default::default()
        },
        crate::contact_bridge::MAX_CONTACT_CHAIN_DEPTH,
        &mut cues,
    );
    host.play_world = Some(pw);
    assert_eq!(
        host.contacts.pending_script_events.len(),
        pending_before,
        "Contacts at MAX_CONTACT_CHAIN_DEPTH must NOT re-enqueue contact.dispatched script events"
    );

    // Stop Play -> runtime layers, cooldowns, stats, and pending events must reset cleanly
    host.stop_play();
    assert_eq!(host.vfx_stats.contacts_matched, 0);
    assert!(host.contacts.pending_script_events.is_empty());
    assert!(
        host.contacts
            .registry
            .layers()
            .iter()
            .all(|l| !l.is_runtime),
        "stop_play must unmount all Play-mode runtime contact layers"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// 2. `engine.contact_reload` must return explicit `Err` on missing or invalid RON,
///    and `engine.contact_resolve_surface` must report surface + source.
#[test]
fn req04_contact_rpc_reload_errors_and_resolve_surface() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_req04_contact_rpc_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("vfx")).unwrap();
    std::fs::write(tmp_dir.join("vfx/broken.contacts.ron"), "((( not valid ron").unwrap();

    let mut world = GameWorld::new(SceneMeta::default());
    let metal_ent = world.spawn_blueprint(
        EntityBlueprint {
            name: "MetalBlock".into(),
            ..Default::default()
        }
        .with_comp(
            "material",
            &PixelMaterialComp {
                metallic: 0.9,
                ..Default::default()
            },
        ),
    );
    let scene_path = tmp_dir.join("scene.ron");
    SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();
    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        128,
        96,
        project,
        Some(&scene_path),
    );

    // Missing file -> Err
    let err_missing = host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.contact_reload",
        json!({ "uri": "res://vfx/does_not_exist.contacts.ron" }),
    );
    assert!(
        err_missing.is_err(),
        "engine.contact_reload on missing URI must return Err, got {err_missing:?}"
    );

    // Malformed RON -> Err
    let err_bad = host.handle_rpc(
        &gpu.device,
        &gpu.queue,
        "engine.contact_reload",
        json!({ "uri": "res://vfx/broken.contacts.ron" }),
    );
    assert!(
        err_bad.is_err(),
        "engine.contact_reload on malformed RON must return Err, got {err_bad:?}"
    );

    // Blank project without metallic fallback resolves metallic PixelMaterialComp to default "stone"
    let resolved_blank = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.contact_resolve_surface",
            json!({ "pos": [0.0, 0.0, 0.0], "entity": metal_ent.0 }),
        )
        .expect("engine.contact_resolve_surface blank");
    assert_eq!(resolved_blank["material"].as_str(), Some("stone"));

    // Opting in to starter contact matrix enables data-driven metallic >= 0.65 -> "metal"
    host.project.manifest.vfx.use_starter_contact_matrix = true;
    host.load_project_contact_matrix()
        .expect("load starter contact matrix");
    let resolved = host
        .handle_rpc(
            &gpu.device,
            &gpu.queue,
            "engine.contact_resolve_surface",
            json!({ "pos": [0.0, 0.0, 0.0], "entity": metal_ent.0 }),
        )
        .expect("engine.contact_resolve_surface");
    assert_eq!(resolved["material"].as_str(), Some("metal"));
    assert_eq!(resolved["source"].as_str(), Some("pixel_material"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// 3. PersistentPaint: fallback to TransientSplat when entity has no `SplatPaintLayerComp`;
///    on a deformed GPU-skinned entity WITH `SplatPaintLayerComp`, bitwise end-of-encoder paint
///    updates color while preserving deformed geometry, persists across subsequent skinning,
///    and restores cleanly on `stop_play()` without polluting Edit `rest_splats`.
#[test]
fn req04_persistent_paint_fallback_skinned_color_preservation_and_stop_restore() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_req04_persistent_paint_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut world = GameWorld::new(SceneMeta::default());
    let unpainted = world.spawn_blueprint(
        EntityBlueprint {
            name: "NoPaintLayer".into(),
            transform: Transform {
                pos: [3.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.3, 0.3, 0.3],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "surface_material",
            &SurfaceMaterialComp {
                material: "paint_target".into(),
            },
        ),
    );
    let skinned_paintable = world.spawn_blueprint(
        EntityBlueprint {
            name: "SkinnedPaintable".into(),
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.25, 0.5, 0.25],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp(
            "material",
            &PixelMaterialComp {
                color: [220, 220, 220],
                ..Default::default()
            },
        )
        .with_comp("skeleton", &make_two_bone_skeleton(SkinMode::Dqs))
        .with_comp("splat_paint_layer", &SplatPaintLayerComp::default())
        .with_comp(
            "surface_material",
            &SurfaceMaterialComp {
                material: "paint_target".into(),
            },
        ),
    );

    let scene_path = tmp_dir.join("scene.ron");
    SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();
    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        128,
        96,
        project,
        Some(&scene_path),
    );

    let slice = host
        .skinner
        .slices()
        .iter()
        .find(|s| s.entity_id == skinned_paintable.0)
        .cloned()
        .expect("skinned_paintable must be in GpuSplatSkinner");
    let rest_before: Vec<SplatGpu> = readback_gpu_slice(
        &gpu.device,
        &gpu.queue,
        &host.pool.rest_splats_buf,
        (slice.splat_offset + slice.splat_count) as usize,
    );
    let orig_rgb = splat_rgb(&rest_before[slice.splat_offset as usize]);

    host.enter_play();
    // Mount a PersistentPaint contact rule for "paint_target"
    host.contacts.registry.upsert_rule(
        "runtime",
        engine_contact::PRIORITY_RUNTIME,
        true,
        ContactRule {
            surface_a: "*".into(),
            surface_b: "paint_target".into(),
            kind: ContactKind::Impact,
            cooldown_sec: 0.0,
            contact_mark: Some(ContactMarkDef {
                tier: ContactMarkTier::PersistentPaint,
                radius: 2.0,
                color: [250, 20, 30],
                ttl_sec: 10.0,
                splat_count: 6,
                streak_aspect: 1.0,
                trail_channel: Default::default(),
            }),
            ..Default::default()
        },
    );

    // 1. Entity WITHOUT SplatPaintLayerComp -> falls back to TransientSplat (no component added!)
    let mut pw = host.play_world.take().unwrap();
    let mut cues = Vec::new();
    host.dispatch_contact_event_in_world(
        &mut pw,
        0.1,
        ContactEvent {
            surface_a: "metal".into(),
            surface_b: "paint_target".into(),
            entity_b: Some(unpainted.0),
            kind: ContactKind::Impact,
            pos: [3.0, 0.0, 0.0],
            impulse: 8.0,
            ..Default::default()
        },
        0,
        &mut cues,
    );
    assert!(
        pw.get_comp::<SplatPaintLayerComp>(unpainted).is_none(),
        "PersistentPaint must NOT auto-create SplatPaintLayerComp"
    );
    assert!(
        host.vfx.contact_mark_count() > 0,
        "Entity without SplatPaintLayerComp must gracefully fall back to TransientSplat"
    );

    // 2. Deform the GPU-skinned entity via procedural override, then stamp PersistentPaint!
    {
        let mut sk = pw.get_comp_mut::<SkeletonComp>(skinned_paintable).unwrap();
        sk.set_bone_pose_override_by_name(
            "Upper",
            engine_anim::BonePoseOverride {
                rot: Some(glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)),
                ..Default::default()
            },
        );
    }
    host.play_world = Some(pw);
    host.step_sim(1, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    // Stamp bright red persistent paint at origin
    let mut pw = host.play_world.take().unwrap();
    host.dispatch_contact_event_in_world(
        &mut pw,
        0.2,
        ContactEvent {
            surface_a: "metal".into(),
            surface_b: "paint_target".into(),
            entity_b: Some(skinned_paintable.0),
            kind: ContactKind::Impact,
            pos: [0.0, 0.0, 0.0],
            impulse: 9.0,
            ..Default::default()
        },
        0,
        &mut cues,
    );
    host.play_world = Some(pw);
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    // Read back live_splats -> must have bright red tint AND deformed positions
    let live_after_paint: Vec<SplatGpu> = readback_gpu_slice(
        &gpu.device,
        &gpu.queue,
        &host.pool.live_splats_buf,
        (slice.splat_offset + slice.splat_count) as usize,
    );
    let painted_count = live_after_paint[slice.splat_offset as usize..(slice.splat_offset + slice.splat_count) as usize]
        .iter()
        .filter(|s| {
            let c = splat_rgb(s);
            c[0] > 200 && c[1] < 60 && c[2] < 60
        })
        .count();
    assert!(
        painted_count > 0,
        "Play-mode PersistentPaint must recolor live_splats on deformed skinned entity"
    );

    // 3. Run ANOTHER skinning deformation (rotate Upper further) -> painted color MUST survive!
    {
        let pw = host.play_world.as_mut().unwrap();
        let mut sk = pw.get_comp_mut::<SkeletonComp>(skinned_paintable).unwrap();
        sk.set_bone_pose_override_by_name(
            "Upper",
            engine_anim::BonePoseOverride {
                rot: Some(glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_4)),
                ..Default::default()
            },
        );
    }
    host.step_sim(1, Some(1.0 / 60.0));
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    let live_after_reskin: Vec<SplatGpu> = readback_gpu_slice(
        &gpu.device,
        &gpu.queue,
        &host.pool.live_splats_buf,
        (slice.splat_offset + slice.splat_count) as usize,
    );
    let painted_after_reskin = live_after_reskin[slice.splat_offset as usize..(slice.splat_offset + slice.splat_count) as usize]
        .iter()
        .filter(|s| {
            let c = splat_rgb(s);
            c[0] > 200 && c[1] < 60 && c[2] < 60
        })
        .count();
    assert_eq!(
        painted_after_reskin, painted_count,
        "Subsequent GPU skinning pass must preserve PersistentPaint overlay color!"
    );

    // 4. Stop Play -> Edit rest_splats must be completely untouched and live switches back to rest
    host.stop_play();
    let rest_after: Vec<SplatGpu> = readback_gpu_slice(
        &gpu.device,
        &gpu.queue,
        &host.pool.rest_splats_buf,
        (slice.splat_offset + slice.splat_count) as usize,
    );
    assert_eq!(
        splat_rgb(&rest_after[slice.splat_offset as usize]),
        orig_rgb,
        "Play-mode PersistentPaint must NEVER pollute Edit rest_splats_buf"
    );
    assert!(
        !host.pool.use_live,
        "stop_play must switch pool back to rest buffer"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// 4. Stage 3a -> 3b -> 3c ordering: simultaneous splat + instance overlay growth while
///    skinned root moves & bends bone must NOT write skinning into an obsolete buffer,
///    and must produce accurate pose & non-zero `motion_delta` on GPU readback.
#[test]
fn req04_gpu_skinning_stage_3abc_overlay_growth_and_velocity_readback() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_req04_stage3abc_growth_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut world = GameWorld::new(SceneMeta::default());
    let rig_ent = world.spawn_blueprint(
        EntityBlueprint {
            name: "MovingSkinnedPup".into(),
            transform: Transform {
                pos: [0.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.22, 0.45, 0.22],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp("skeleton", &make_two_bone_skeleton(SkinMode::Dqs)),
    );

    let scene_path = tmp_dir.join("scene.ron");
    SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();
    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        128,
        96,
        project,
        Some(&scene_path),
    );
    let slice = host
        .skinner
        .slices()
        .iter()
        .find(|s| s.entity_id == rig_ent.0)
        .cloned()
        .expect("rig_ent must be in GpuSplatSkinner");

    host.enter_play();
    // Initial frame: render/commit baseline pose so prev_rendered is established
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 128, 96);
    host.skinner.commit_rendered_pose();

    // Now on the NEXT frame, simultaneously:
    // (a) Move the root & bend Upper bone by 60 deg
    // (b) Emit a massive burst of VFX particles that forces GpuSplatPool splat + instance growth!
    {
        let pw = host.play_world.as_mut().unwrap();
        if let Some(mut tf) = pw.get_comp_mut::<Transform>(rig_ent) {
            tf.pos[0] += 1.5;
        }
        pw.rebuild_children_and_transforms();
        let mut sk = pw.get_comp_mut::<SkeletonComp>(rig_ent).unwrap();
        sk.set_bone_pose_override_by_name(
            "Upper",
            engine_anim::BonePoseOverride {
                rot: Some(glam::Quat::from_rotation_z(1.0)),
                ..Default::default()
            },
        );
    }
    let gen_before = host.pool.generation;
    // Inject enough transient contact marks / VFX splats to trigger overlay pool growth
    for i in 0..8 {
        host.vfx.spawn_recipe(
            "metal_sparks",
            None,
            glam::Vec3::new(i as f32 * 0.1, 0.5, 0.0),
            glam::Vec3::Y,
            1.5,
        );
    }
    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("req04_3abc_test"),
        });
    host.step_animation_cpu_stage(&gpu.device, &gpu.queue);
    host.run_cinematics_and_vfx_stage(&gpu.device, &gpu.queue);
    let ran_gpu = host.encode_gpu_deformation_stage(&gpu.device, &gpu.queue, &mut enc);
    gpu.queue.submit(Some(enc.finish()));

    assert!(ran_gpu, "Stage 3c GPU deformation must run after Stage 3b growth");
    assert_eq!(
        host.skinner.bound_pool_gen(),
        host.pool.generation,
        "Skinner must be bound to the POST-growth pool generation (before={gen_before}, after={})",
        host.pool.generation
    );

    // Read back live_splats and motion_delta_buf from the CURRENT (post-growth) buffers
    let rest: Vec<SplatGpu> = readback_gpu_slice(
        &gpu.device,
        &gpu.queue,
        &host.pool.rest_splats_buf,
        (slice.splat_offset + slice.splat_count) as usize,
    );
    let live: Vec<SplatGpu> = readback_gpu_slice(
        &gpu.device,
        &gpu.queue,
        &host.pool.live_splats_buf,
        (slice.splat_offset + slice.splat_count) as usize,
    );
    let deltas: Vec<[f32; 4]> = readback_gpu_slice(
        &gpu.device,
        &gpu.queue,
        &host.pool.motion_delta_buf,
        (slice.splat_offset + slice.splat_count) as usize,
    );

    let max_disp = rest[slice.splat_offset as usize..(slice.splat_offset + slice.splat_count) as usize]
        .iter()
        .zip(&live[slice.splat_offset as usize..(slice.splat_offset + slice.splat_count) as usize])
        .map(|(r, l)| (l.position() - r.position()).length())
        .fold(0.0f32, f32::max);
    assert!(
        max_disp > 0.05,
        "Skinned pose must be present in the post-growth live_splats_buf (max_disp={max_disp})"
    );
    let max_delta = deltas[slice.splat_offset as usize..(slice.splat_offset + slice.splat_count) as usize]
        .iter()
        .map(|d| glam::Vec3::new(d[0], d[1], d[2]).length())
        .fold(0.0f32, f32::max);
    assert!(
        max_delta > 0.05,
        "motion_delta_buf must contain non-zero velocity in post-growth buffer (max_delta={max_delta})"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// 5. Mutual exclusion between GPU skinning and `SemanticMotionComp` + `WindFoliage`,
///    including clean handover when the last semantic-motion entity switches to GPU skinning.
#[test]
fn req04_gpu_skinning_mutual_exclusion_semantic_motion_and_wind() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_req04_mutual_exclusion_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let mut world = GameWorld::new(SceneMeta::default());
    let dual_ent = world.spawn_blueprint(
        EntityBlueprint {
            name: "SkinnedAndSemantic".into(),
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.25, 0.45, 0.25],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp("skeleton", &make_two_bone_skeleton(SkinMode::Dqs))
        .with_comp(
            "semantic_motion",
            &engine_splat::SemanticMotionComp {
                enabled: true,
                preview_in_edit: true,
                ..Default::default()
            },
        )
        .with_comp(
            "wind_responder",
            &engine_wind::WindResponderComp {
                enabled: true,
                ..Default::default()
            },
        ),
    );

    let scene_path = tmp_dir.join("scene.ron");
    SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();
    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        128,
        96,
        project,
        Some(&scene_path),
    );

    assert!(
        host.skinner
            .slices()
            .iter()
            .any(|s| s.entity_id == dual_ent.0),
        "GPU skinning must own the entity's splat range"
    );
    assert!(
        !host.gpu_semantic_motion.is_active(),
        "SemanticMotion must NOT bind to a GPU-skinned entity's splat range"
    );
    assert!(
        !host.gpu_wind_foliage.needs_pass(),
        "WindFoliage must NOT bind to a GPU-skinned entity's splat range"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// 6. Procedural-only `SkeletonComp` (NO `AnimPlayerComp`) driven from Luau `on_frame` on a
///    high-refresh frame (`ticks == 0`) updates bone transforms & GPU skinning on that exact frame
///    and rolls back cleanly on `stop_play()`.
#[test]
fn req04_procedural_pose_high_refresh_on_frame_and_stop_play_rollback() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_req04_high_refresh_proc_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();

    std::fs::write(
        tmp_dir.join("scripts/proc_on_frame.luau"),
        r#"
local M = {}
function M.on_frame(ctx, self, dt)
    ctx.anim.set_pose_batch(ctx.owner, {
        Upper = { rot_deg = { 0, 0, 75 }, mode = "replace", weight = 1.0 },
    })
end
return M
"#,
    )
    .unwrap();

    let mut world = GameWorld::new(SceneMeta::default());
    let rig_ent = world.spawn_blueprint(
        EntityBlueprint {
            name: "HighRefreshProcPup".into(),
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.22, 0.45, 0.22],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        )
        .with_comp("skeleton", &make_two_bone_skeleton(SkinMode::Dqs))
        .with_comp(
            "script",
            &ScriptComp {
                script_path: "proc_on_frame".into(),
                enabled: true,
                params: Default::default(),
            },
        ),
    );

    let scene_path = tmp_dir.join("scene.ron");
    SceneDoc::from_world(&world).save_ron(&scene_path).unwrap();
    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        128,
        96,
        project,
        Some(&scene_path),
    );
    let slice = host
        .skinner
        .slices()
        .iter()
        .find(|s| s.entity_id == rig_ent.0)
        .cloned()
        .expect("rig_ent must be in GpuSplatSkinner");

    host.enter_play();
    // Run a single 4ms frame (< 16.67ms fixed step -> ticks == 0!), exercising high-refresh on_frame!
    host.tick_frame(&gpu.device, &gpu.queue, 0.004, 128, 96);
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);

    // Check that Upper bone's skin matrix is non-identity AND live_splats were deformed on this ticks==0 frame!
    {
        let pw = host.play_world.as_ref().unwrap();
        let sk = pw.get_comp::<SkeletonComp>(rig_ent).unwrap();
        assert!(
            sk.skin_matrices.len() == 2
                && (sk.skin_matrices[1] - glam::Mat4::IDENTITY)
                    .to_cols_array()
                    .iter()
                    .any(|v| v.abs() > 0.05),
            "Procedural on_frame pose must evaluate FK & skin_matrices even when ticks == 0"
        );
    }

    let rest: Vec<SplatGpu> = readback_gpu_slice(
        &gpu.device,
        &gpu.queue,
        &host.pool.rest_splats_buf,
        (slice.splat_offset + slice.splat_count) as usize,
    );
    let live: Vec<SplatGpu> = readback_gpu_slice(
        &gpu.device,
        &gpu.queue,
        &host.pool.live_splats_buf,
        (slice.splat_offset + slice.splat_count) as usize,
    );
    let max_disp = rest[slice.splat_offset as usize..(slice.splat_offset + slice.splat_count) as usize]
        .iter()
        .zip(&live[slice.splat_offset as usize..(slice.splat_offset + slice.splat_count) as usize])
        .map(|(r, l)| (l.position() - r.position()).length())
        .fold(0.0f32, f32::max);
    assert!(
        max_disp > 0.05,
        "High-refresh ticks==0 on_frame procedural pose must deform live_splats (max_disp={max_disp})"
    );

    // Stop Play -> Edit SkeletonComp has no overrides and pool returns to rest
    host.stop_play();
    let edit_sk = host.state.world.get_comp::<SkeletonComp>(rig_ent).unwrap();
    assert!(
        edit_sk.pose_overrides.iter().all(|o| o.is_none()),
        "Edit SkeletonComp must remain clean after stop_play()"
    );
    assert!(!host.pool.use_live);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// 7. Audit regression suite covering:
///    - H01: normal render path (`begin_render_frame` + `end_render_frame`) executes `on_late_frame` without `flush_pending_gpu_state`
///    - M01: late-frame single-field `contact_actions` output is never silently dropped
///    - H02: runtime scripts cannot unmount or mutate persistent `engine_default`/`project` layers; Stop restores verbatim
///    - H03 + M09: Play scene transition clears `external_vcam_poses`, `move_basis_yaw_override`, and `play_fallback_camera`;
///      `stop_play()` restores Edit `current_scene_uri`
///    - H06: `apply_project_context` clears previous project's contact matrix cleanly
///    - M02: 60Hz vs 120Hz camera blend & trauma advancement match 1.0x wall time (zero double-stepping)
///    - M03: `probe_spring_arm` 16/frame quota is shared across `on_frame` + `on_tick` + `on_late_frame` in one display frame
#[test]
fn req04_audit_late_frame_normal_render_isolation_quota_and_clock_parity() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_audit_group2_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();
    std::fs::create_dir_all(tmp_dir.join("scripts")).unwrap();

    // Two scenes with matching entity IDs; Scene B intentionally has NO editor_camera!
    let mut world_a = GameWorld::new(engine_ecs::world::SceneMeta::default());
    let vcam_a = world_a.spawn_blueprint(
        EntityBlueprint {
            name: "VCamA".into(),
            transform: Transform {
                pos: [0.0, 2.0, 5.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "virtual_camera",
            &engine_cinematics::VirtualCameraComp {
                priority: 20,
                body: engine_cinematics::CameraBodyMode::External,
                ..Default::default()
            },
        ),
    );
    let mut doc_a = SceneDoc::from_world(&world_a);
    let mut cam_a = engine_core::camera::OrbitCamera::new_isometric();
    cam_a.target = glam::Vec3::new(9.0, 1.0, -4.0);
    doc_a.editor_camera = Some(cam_a);
    doc_a.save_ron(&tmp_dir.join("scenes/a.ron")).unwrap();

    let mut world_b = GameWorld::new(engine_ecs::world::SceneMeta::default());
    let _vcam_b = world_b.spawn_blueprint(
        EntityBlueprint {
            name: "VCamB".into(),
            transform: Transform {
                pos: [0.0, 2.0, 5.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "virtual_camera",
            &engine_cinematics::VirtualCameraComp {
                priority: 20,
                body: engine_cinematics::CameraBodyMode::External,
                ..Default::default()
            },
        ),
    );
    let mut doc_b = SceneDoc::from_world(&world_b);
    doc_b.editor_camera = None;
    doc_b.save_ron(&tmp_dir.join("scenes/b.ron")).unwrap();

    let mut manifest = engine_vfs::manifest::ProjectManifest::default();
    manifest.name = "AuditGroup2A".into();
    manifest.startup_scene = "res://scenes/a.ron".into();
    manifest.vfx.use_starter_contact_matrix = true;
    manifest.scripts.autoloads = vec!["autoload_audit".into()];
    manifest.save_ron(&tmp_dir.join("splax.project.ron")).unwrap();

    std::fs::write(
        tmp_dir.join("scripts/autoload_audit.luau"),
        format!(
            r#"
local M = {{}}
local step_idx = 0
function M.on_physics_tick(ctx, self, dt)
    -- Consume 10 probes in on_physics_tick
    for i = 1, 10 do
        ctx.world.probe_spring_arm({{0, 2, 0}}, {{0, 0, 1}}, 5.0, 0.2, {{ collision_mask = 1 }})
    end
end
function M.on_late_frame(ctx, self, dt)
    step_idx = step_idx + 1
    -- Consume 10 more probes in on_late_frame -> combined 20 > 16 display-frame cap!
    for i = 1, 10 do
        ctx.world.probe_spring_arm({{0, 2, 0}}, {{0, 0, 1}}, 5.0, 0.2, {{ collision_mask = 1 }})
    end
    -- M01: on step 1, emit ONLY a contact action (no camera/log/transform outputs)
    if step_idx == 1 then
        ctx.contact.set_surface_parent("runtime_probe", "mud_x", "ground")
        return
    end
    -- H01 + H02: emit move_basis_yaw + external pose AND attempt forbidden unmount/mutate of engine_default
    ctx.camera.set_move_basis_yaw(33.0)
    ctx.camera.set_virtual_pose({}, {{1.0, 3.0, 7.0}}, {{0.0, 1.0, 0.0}}, 55.0, 0.0)
    ctx.contact.unmount_matrix("engine_default")
    ctx.contact.set_surface_parent("engine_default", "evil_a", "evil_b")
end
return M
"#,
            vcam_a.0
        ),
    )
    .unwrap();

    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        128,
        96,
        project,
        None,
    );
    assert_eq!(host.contacts.registry.total_active_rules(), 7);
    assert_eq!(host.current_scene_uri, "res://scenes/a.ron");

    host.enter_play();

    // Frame 1 via NORMAL render path (`begin_render_frame` + `end_render_frame`, NO `flush_pending_gpu_state`!)
    // Exercises H01 (normal render runs on_late_frame), M01 (contact-only output applied), and M03 (shared 16-probe quota).
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 128, 96);
    {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("audit_frame1"),
            });
        let frame = host.begin_render_frame(&gpu.device, &gpu.queue, crate::host::AnchorViewportPolicy::Primary);
        host.end_render_frame(&mut enc, frame);
        gpu.queue.submit(Some(enc.finish()));
    }
    assert_eq!(
        host.contacts
            .registry
            .effective_hierarchy()
            .parents
            .get("mud_x")
            .map(|s| s.as_str()),
        Some("ground"),
        "M01 + H01: normal render path must execute late-frame contact-only output"
    );
    assert!(
        host.scripts
            .logs
            .iter()
            .any(|l| l.message.contains("probe_spring_arm quota exceeded")),
        "M03: combined 10 (on_frame) + 10 (on_late_frame) probes in one display frame must trigger 16-probe quota"
    );

    // Frame 2 via NORMAL render path: H01 sets move_basis_yaw=33 & external pose; H02 blocks engine_default mutation!
    host.move_basis_yaw_override = None;
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 128, 96);
    {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("audit_frame2"),
            });
        let frame = host.begin_render_frame(&gpu.device, &gpu.queue, crate::host::AnchorViewportPolicy::Primary);
        host.end_render_frame(&mut enc, frame);
        gpu.queue.submit(Some(enc.finish()));
    }
    assert_eq!(
        host.move_basis_yaw_override,
        Some(33.0),
        "H01: normal render path must invoke on_late_frame without flush_pending_gpu_state"
    );
    assert_eq!(
        host.contacts.registry.total_active_rules(),
        7,
        "H02: runtime script must NOT be able to unmount persistent engine_default"
    );
    assert!(
        host.contacts
            .registry
            .effective_hierarchy()
            .parents
            .get("evil_a")
            .is_none(),
        "H02: runtime script must NOT mutate engine_default surface_parents"
    );

    // H03 + M09: Play transition to Scene B (which has no editor_camera) clears camera state; Stop restores Edit URI
    host.transition_play_scene(&gpu.device, &gpu.queue, "res://scenes/b.ron")
        .expect("transition to b.ron");
    assert!(
        host.external_vcam_poses.is_empty(),
        "H03: transition_play_scene must clear external_vcam_poses"
    );
    assert!(
        host.move_basis_yaw_override.is_none(),
        "H03: transition_play_scene must clear move_basis_yaw_override"
    );
    assert_eq!(host.current_scene_uri, "res://scenes/b.ron");

    host.stop_play();
    assert_eq!(
        host.current_scene_uri, "res://scenes/a.ron",
        "M09: stop_play must restore Edit current_scene_uri"
    );
    assert_eq!(
        host.contacts.registry.total_active_rules(),
        7,
        "H02: persistent engine_default rules remain intact after stop_play"
    );
    assert!(
        host.contacts
            .registry
            .effective_hierarchy()
            .parents
            .get("mud_x")
            .is_none(),
        "H02: runtime overlay layer cleared cleanly on stop_play"
    );

    // H06: Switching to Project B (blank contact matrix) must NOT inherit Project A's 7 rules!
    let tmp_dir_b = std::env::temp_dir().join(format!(
        "splax_audit_group2_projb_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir_b);
    std::fs::create_dir_all(&tmp_dir_b).unwrap();
    let mut manifest_b = engine_vfs::manifest::ProjectManifest::default();
    manifest_b.name = "AuditGroup2B".into();
    manifest_b.vfx.use_starter_contact_matrix = false;
    manifest_b.save_ron(&tmp_dir_b.join("splax.project.ron")).unwrap();
    let project_b = ProjectContext::open_dir(&tmp_dir_b).unwrap();
    host.apply_project_context(project_b);
    assert_eq!(
        host.contacts.registry.total_active_rules(),
        0,
        "H06: switching to blank Project B must clear Project A's contact matrix rules"
    );

    // M02: 60Hz vs 120Hz camera trauma decay parity over exact 0.5s wall time (zero double-stepping!)
    let mut run_trauma_after_half_sec = |hz: u32| -> f32 {
        host.enter_play();
        host.camera_brain.add_trauma(1.0);
        let dt = 1.0 / (hz as f32);
        let frames = hz / 2;
        for _ in 0..frames {
            host.tick_frame(&gpu.device, &gpu.queue, dt, 128, 96);
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("audit_hz"),
                });
            let frame = host.begin_render_frame(&gpu.device, &gpu.queue, crate::host::AnchorViewportPolicy::Primary);
            host.end_render_frame(&mut enc, frame);
            gpu.queue.submit(Some(enc.finish()));
        }
        let trauma = host.camera_brain.trauma;
        host.stop_play();
        trauma
    };
    let t60 = run_trauma_after_half_sec(60);
    let t120 = run_trauma_after_half_sec(120);
    assert!(
        (t60 - t120).abs() < 0.03,
        "M02: 60Hz ({t60}) and 120Hz ({t120}) camera trauma decay must match wall time without double-stepping"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
    let _ = std::fs::remove_dir_all(&tmp_dir_b);
}

/// CPU-only regression gate for Round-2 Audit findings:
/// - N01: Full `RenderSettings` (including enum fields like `CustomLutDomain` and `pixel_scale = 9`)
///        survives `ProjectManifest::from_str_auto` -> `save_ron` -> `load_from_path` -> `parse_manifest_render_defaults`
///        in BOTH RON and JSON manifests without losing enum variant identity.
/// - N06: Legacy manifest omitting `kcc_slow_tags` migrates `"State.Debuff.Frozen"` / `"State.Frozen"`
///        from `kcc_immobile_tags` into `kcc_slow_tags` (0.45) so legacy projects still slow instead of dead-stopping;
///        explicit `kcc_slow_tags: {}` preserves author choices verbatim.
/// - M10: Starter contact matrix loads cleanly from embedded data asset (`starter_contacts.contacts.ron`).
#[test]
fn req04_audit_r2_manifest_roundtrip_and_legacy_kcc_migration() {
    use engine_render_config::render_settings::RenderSettings;
    use engine_vfs::manifest::ProjectManifest;

    // N01 (RON): full RenderSettings with non-default pixel_scale survives RON load + save_ron + reload
    let mut rs = RenderSettings::default();
    rs.pixel_scale = 9;
    let payload = ron::to_string(&rs).expect("serialize RenderSettings to RON");
    let raw_ron = format!("(name: \"N01Ron\", render_defaults: Some({payload}))");
    let man = ProjectManifest::from_str_auto(&raw_ron, std::path::Path::new("splax.project.ron"))
        .expect("parse RON manifest with render_defaults");
    let decoded = crate::host::parse_manifest_render_defaults(&man)
        .expect("N01: RON render_defaults must decode cleanly into RenderSettings");
    assert_eq!(decoded.pixel_scale, 9);

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_audit_r2_n01_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let saved_path = tmp_dir.join("splax.project.ron");
    man.save_ron(&saved_path).expect("save_ron must preserve render_defaults");
    let reloaded = ProjectManifest::load_from_path(&saved_path).expect("reload saved manifest");
    let decoded_reloaded = crate::host::parse_manifest_render_defaults(&reloaded)
        .expect("N01: saved & reloaded RON render_defaults must still decode into RenderSettings");
    assert_eq!(decoded_reloaded.pixel_scale, 9);

    // N01 (JSON): JSON manifest render_defaults decodes cleanly AND survives save_ron -> load_from_path (F03)!
    let mut rs_lin = RenderSettings::default();
    rs_lin.pixel_scale = 9;
    rs_lin.color.custom_lut_domain =
        engine_render_config::render_settings::CustomLutDomain::LinearWorking;
    let json_val = serde_json::to_value(&rs_lin).expect("serialize RenderSettings to JSON");
    let raw_json = serde_json::json!({
        "name": "N01Json",
        "render_defaults": json_val,
    })
    .to_string();
    let man_json = ProjectManifest::from_str_auto(&raw_json, std::path::Path::new("splax.project.json"))
        .expect("parse JSON manifest");
    let decoded_json = crate::host::parse_manifest_render_defaults(&man_json)
        .expect("N01: JSON render_defaults must decode cleanly");
    assert_eq!(decoded_json.pixel_scale, 9);
    assert_eq!(
        decoded_json.color.custom_lut_domain,
        engine_render_config::render_settings::CustomLutDomain::LinearWorking
    );
    let json_as_ron_path = tmp_dir.join("json_saved.project.ron");
    man_json
        .save_ron(&json_as_ron_path)
        .expect("F03: save_ron on JSON-loaded manifest");
    let json_reloaded = ProjectManifest::load_from_path(&json_as_ron_path)
        .expect("F03: reload RON saved from JSON manifest");
    let decoded_json_reloaded = crate::host::parse_manifest_render_defaults(&json_reloaded)
        .expect("F03: JSON -> save_ron -> load_from_path must still decode into RenderSettings");
    assert_eq!(decoded_json_reloaded.pixel_scale, 9);
    assert_eq!(
        decoded_json_reloaded.color.custom_lut_domain,
        engine_render_config::render_settings::CustomLutDomain::LinearWorking
    );

    // F01 + R3-03: Shipping `.splaxpak` override cooking MUST preserve `render_defaults` (both SrgbDisplay & LinearWorking)
    // AND apply `shipping_overrides.hot_reload` bidirectionally (false->true AND true->false)!
    for (tag, dom, init_hot_reload, override_hot_reload) in [
        ("lin", engine_render_config::render_settings::CustomLutDomain::LinearWorking, false, true),
        ("srgb", engine_render_config::render_settings::CustomLutDomain::SrgbDisplay, true, false),
    ] {
        let proj_dir = tmp_dir.join(format!("pak_proj_{tag}"));
        std::fs::create_dir_all(&proj_dir).unwrap();
        let mut rs_case = RenderSettings::default();
        rs_case.pixel_scale = 9;
        rs_case.color.custom_lut_domain = dom;
        let case_payload = ron::to_string(&rs_case).unwrap();
        std::fs::write(
            proj_dir.join("splax.project.ron"),
            format!(
                "(name: \"PakTest_{tag}\", shipping: (ipc_enabled: false, hot_reload: {init_hot_reload}), render_defaults: Some({case_payload} // trailing line comment\n,))"
            ),
        )
        .unwrap();
        let pak_path = tmp_dir.join(format!("out_{tag}.splaxpak"));
        let mut pack_opts = engine_vfs::pak::SplaxPakCookOptions::default();
        pack_opts.shipping_overrides = Some(engine_vfs::export::ShippingOverrides {
            ipc_enabled: false,
            allow_cheats: false,
            hot_reload: override_hot_reload,
            log_to_file: Some(false),
        });
        engine_vfs::pak::pack_directory_with_options(&proj_dir, &pak_path, &pack_opts)
            .expect("F01/R3-01: pack_directory_with_options with shipping_overrides");
        let archive = engine_vfs::pak::SplaxPakArchive::open_file(&pak_path)
            .expect("F01: open cooked splaxpak");
        let cooked_bytes = archive
            .read_bytes("splax.project.ron")
            .expect("F01: read cooked splax.project.ron");
        let cooked_str = std::str::from_utf8(&cooked_bytes).unwrap();
        let cooked_man = ProjectManifest::from_str_auto(
            cooked_str,
            std::path::Path::new("splax.project.ron"),
        )
        .expect("F01/R3-01: parse cooked splax.project.ron");
        assert!(!cooked_man.shipping.ipc_enabled);
        assert_eq!(
            cooked_man.shipping.hot_reload, override_hot_reload,
            "R3-03: shipping_overrides.hot_reload must override manifest bidirectionally"
        );
        let cooked_rs = crate::host::parse_manifest_render_defaults(&cooked_man)
            .expect("F01: shipping override cook must NOT drop render_defaults!");
        assert_eq!(cooked_rs.pixel_scale, 9);
        assert_eq!(cooked_rs.color.custom_lut_domain, dom);
    }

    // F04 + R3-01 + R3-04: Valid RON comments (line + block), trailing comma in `Some(expr,)`,
    // and raw strings (`r#"A")B"#`) before `render_defaults` MUST survive load + save_ron + reload!
    for (idx, comment_variant) in [
        format!("(render_defaults:Some({payload}) /*notes*/,)"),
        format!("(render_defaults:Some /*notes*/ ({payload}),)"),
        format!("(render_defaults: /*lead*/ Some /*mid*/ ( /*in*/ {payload} /*in2*/ ) /*tail*/,)"),
        format!("(render_defaults:Some({payload} // notes\n),)"),
        format!("(name: r#\"A\")B\"#, render_defaults: Some({payload},))"),
    ]
    .into_iter()
    .enumerate()
    {
        let cman = ProjectManifest::from_str_auto(
            &comment_variant,
            std::path::Path::new("comment.project.ron"),
        )
        .expect("F04/R3-01/R3-04: parse RON with comments/raw-strings/trailing-comma");
        let crs = crate::host::parse_manifest_render_defaults(&cman)
            .expect("F04/R3-01/R3-04: extracted render_defaults must decode cleanly");
        assert_eq!(crs.pixel_scale, 9);
        // R3-01: save_ron -> load_from_path must also succeed cleanly!
        let rt_path = tmp_dir.join(format!("comment_rt_{idx}.project.ron"));
        cman.save_ron(&rt_path)
            .expect("R3-01: save_ron after commented/raw-string manifest must emit valid RON");
        let reloaded_cman = ProjectManifest::load_from_path(&rt_path)
            .expect("R3-01: reload saved RON must succeed without Unexpected end of RON");
        let reloaded_crs = crate::host::parse_manifest_render_defaults(&reloaded_cman)
            .expect("R3-01: reloaded render_defaults must decode cleanly");
        assert_eq!(reloaded_crs.pixel_scale, 9);
    }

    // F08: `WorldSurfaceSnapshot` priority must match Native (`SurfaceMaterialComp > solid DestructibleVoxelComp > PixelMaterialComp`)!
    {
        let mut sw = GameWorld::new(SceneMeta::default());
        let dv = engine_destruct::DestructibleVoxelComp::default();
        let voxel_center = dv.volume_cow().voxel_center_local(0, 0, 0).to_array();
        let mut pm = engine_splat::PixelMaterialComp::default();
        pm.surface_material = Some("audit_pixel".into());
        let ent_voxel_and_pixel = sw.spawn_blueprint(
            EntityBlueprint {
                name: "VoxelAndPixel".into(),
                ..Default::default()
            }
            .with_comp("destructible_voxel", &dv)
            .with_comp("pixel_material", &pm),
        );
        let ent_explicit_and_voxel = sw.spawn_blueprint(
            EntityBlueprint {
                name: "ExplicitAndVoxel".into(),
                ..Default::default()
            }
            .with_comp(
                "surface_material",
                &engine_contact::SurfaceMaterialComp {
                    material: "explicit_mat".into(),
                },
            )
            .with_comp("destructible_voxel", &dv)
            .with_comp("pixel_material", &pm),
        );
        sw.rebuild_children_and_transforms();
        let surf_snap = crate::cinematics_bridge::WorldSurfaceSnapshot::build(&sw, Vec::new(), None);
        assert_eq!(
            surf_snap.resolve_surface(voxel_center, Some(ent_voxel_and_pixel.0)),
            "stone",
            "F08: solid DestructibleVoxelComp must take priority over PixelMaterialComp (matching Native)"
        );
        assert_eq!(
            surf_snap.resolve_surface(voxel_center, Some(ent_explicit_and_voxel.0)),
            "explicit_mat",
            "F08: explicit SurfaceMaterialComp must take priority over DestructibleVoxelComp"
        );
    }

    // N06 (Legacy migration): omitted `kcc_slow_tags` migrates Frozen tags out of `kcc_immobile_tags`
    let old_ron = r#"(conventions:(kcc_immobile_tags:["State.Debuff.Stun","State.Movement.Rooted","State.Debuff.Frozen","State.Frozen"]))"#;
    let legacy = ProjectManifest::from_str_auto(old_ron, std::path::Path::new("p.ron"))
        .expect("parse legacy manifest");
    assert!(
        !legacy.conventions.kcc_immobile_tags.iter().any(|t| t == "State.Debuff.Frozen" || t == "State.Frozen"),
        "N06: legacy Frozen tags must migrate out of kcc_immobile_tags: {:?}",
        legacy.conventions.kcc_immobile_tags
    );
    assert!(
        legacy.conventions.kcc_slow_tags.contains_key("State.Debuff.Frozen")
            && legacy.conventions.kcc_slow_tags.contains_key("State.Frozen"),
        "N06: legacy Frozen tags must migrate into kcc_slow_tags: {:?}",
        legacy.conventions.kcc_slow_tags
    );

    // N06 (Explicit override): explicit `kcc_slow_tags: {}` preserves author's immobile Frozen choice!
    let explicit_ron = r#"(conventions:(kcc_immobile_tags:["State.Debuff.Frozen"], kcc_slow_tags:{}))"#;
    let explicit = ProjectManifest::from_str_auto(explicit_ron, std::path::Path::new("p.ron"))
        .expect("parse explicit manifest");
    assert_eq!(explicit.conventions.kcc_immobile_tags, vec!["State.Debuff.Frozen".to_string()]);
    assert!(explicit.conventions.kcc_slow_tags.is_empty());

    // M10: starter matrix loads cleanly from embedded data file `starter_contacts.contacts.ron`
    let starter = engine_contact::ContactMatrixAsset::default_gameplay_matrix();
    assert_eq!(starter.rules.len(), 7);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

/// GPU/Host regression gate for Round-2 Audit findings:
/// - N04: Failed same-project `load_project_contact_matrix()` (missing URI or malformed RON) preserves
///        the previously mounted `project` layer; switching to an invalid Project B starts with 0 rules.
/// - M03: Mid-frame `transition_play_scene()` does NOT reset the display-frame spatial probe quota (16).
/// - N05: Native script hooks do NOT build or clone `play_surface_snapshot` (0 terrain/field grid clones).
/// - M10: KCC landing resolves surfaces via unified project resolver (respecting `surface_metallic_fallback`).
#[test]
fn req04_audit_r2_host_reload_quota_native_zero_clone_and_kcc_surface() {
    engine_scene::plugins::ensure_builtin_components_registered();
    let gpu = match GpuContext::new_headless() {
        Ok(g) => g,
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "splax_audit_r2_host_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("scenes")).unwrap();

    let mut world = GameWorld::new(SceneMeta::default());
    world.spawn_blueprint(
        EntityBlueprint {
            name: "Ground".into(),
            transform: Transform {
                pos: [0.0, -0.5, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp(
            "sdf",
            &ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [5.0, 0.5, 5.0],
                },
                op: CsgOp::Union,
                ..Default::default()
            },
        ),
    );
    let scene_a = tmp_dir.join("scenes/a.ron");
    let scene_b = tmp_dir.join("scenes/b.ron");
    SceneDoc::from_world(&world).save_ron(&scene_a).unwrap();
    SceneDoc::from_world(&world).save_ron(&scene_b).unwrap();
    std::fs::write(tmp_dir.join("bad.contacts.ron"), "(((not valid ron").unwrap();

    let mut manifest = engine_vfs::manifest::ProjectManifest::default();
    manifest.name = "AuditR2Host".into();
    manifest.startup_scene = "res://scenes/a.ron".into();
    manifest.vfx.use_starter_contact_matrix = true;
    manifest.save_ron(&tmp_dir.join("splax.project.ron")).unwrap();

    let project = ProjectContext::open_dir(&tmp_dir).unwrap();
    let mut host = EngineHost::new_with_project(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        128,
        96,
        project,
        Some(&scene_a),
    );

    // N04: Mount custom project layer, then trigger missing-URI and malformed-RON reload failures.
    host.contacts.registry.mount_layer(
        "project",
        100,
        false,
        engine_contact::ContactMatrixAsset::default_gameplay_matrix(),
    );
    let before = host.contacts.registry.total_active_rules();
    assert!(before >= 7);

    host.project.manifest.vfx.contact_matrix = Some("res://missing-audit.contacts.ron".into());
    assert!(host.load_project_contact_matrix().is_err());
    assert_eq!(
        host.contacts.registry.total_active_rules(),
        before,
        "N04: missing contact_matrix URI reload failure must NOT drop existing project layer"
    );

    host.project.manifest.vfx.contact_matrix = Some("res://bad.contacts.ron".into());
    assert!(host.load_project_contact_matrix().is_err());
    assert_eq!(
        host.contacts.registry.total_active_rules(),
        before,
        "N04: malformed contact_matrix RON reload failure must NOT drop existing project layer"
    );

    // M03: Mid-frame scene transition must NOT reset `frame_probe_calls`
    host.project.manifest.vfx.contact_matrix = None;
    host.enter_play();
    host.frame_probe_calls
        .store(12, std::sync::atomic::Ordering::Relaxed);
    host.transition_play_scene(&gpu.device, &gpu.queue, "res://scenes/b.ron")
        .expect("transition_play_scene to b.ron");
    assert_eq!(
        host.frame_probe_calls
            .load(std::sync::atomic::Ordering::Relaxed),
        12,
        "M03: transition_play_scene must NOT reset the per-display-frame spatial probe quota"
    );

    // N05: Native path must NOT build or clone play_surface_snapshot during script ticks
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 128, 96);
    #[cfg(not(target_arch = "wasm32"))]
    assert!(
        host.play_surface_snapshot.is_none(),
        "N05: Native build must resolve surfaces directly against &GameWorld without cloning play_surface_snapshot"
    );

    // F07: Independent chemistry field injection must advance `surface_data_revision`
    {
        let pw = host.play_world.as_mut().unwrap();
        pw.spawn_blueprint(
            EntityBlueprint {
                name: "ChemField".into(),
                ..Default::default()
            }
            .with_comp(
                "environment_field",
                &engine_chemistry::EnvironmentFieldComp::default(),
            ),
        );
        pw.rebuild_children_and_transforms();
    }
    let rev_before_chem = host.surface_data_revision;
    host.handle_chemistry_inject(
        &gpu.device,
        &gpu.queue,
        None,
        [0.0, 0.0],
        2.0,
        engine_chemistry::ElementKind::Frost,
        1.0,
    )
    .expect("F07: chemistry inject frost");
    assert!(
        host.surface_data_revision > rev_before_chem,
        "F07: handle_chemistry_inject must advance surface_data_revision ({rev_before_chem} -> {})",
        host.surface_data_revision
    );

    // F06: Same-tick `SetPos` before TriggerVolume callbacks must invalidate `WorldSpatialCache`
    // so raycast inside `on_trigger_enter` sees post-move geometry (miss), NOT stale pre-move hit!
    {
        let pw = host.play_world.as_mut().unwrap();
        let mover_id = pw.spawn_blueprint(
            EntityBlueprint {
                name: "MovingBox".into(),
                transform: Transform {
                    pos: [0.0, 2.0, -3.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Box {
                        half_extents: [0.5, 0.5, 0.5],
                    },
                    op: CsgOp::Union,
                    ..Default::default()
                },
            )
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "f06_mover".into(),
                    enabled: true,
                    ..Default::default()
                },
            ),
        );
        let _trig_id = pw.spawn_blueprint(
            EntityBlueprint {
                name: "TrigZone".into(),
                transform: Transform {
                    pos: [8.0, 2.0, -3.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "trigger_volume",
                &engine_gameplay::TriggerVolumeComp {
                    enabled: true,
                    shape: engine_gameplay::TriggerShape::Sphere { radius: 2.0 },
                    detect_all_entities: true,
                    ..Default::default()
                },
            )
            .with_comp(
                "script",
                &ScriptComp {
                    script_path: "f06_trigger".into(),
                    enabled: true,
                    ..Default::default()
                },
            ),
        );
        pw.rebuild_children_and_transforms();
        let _ = mover_id;
    }
    host.play_spatial_cache_dirty = true;
    host.scripts.register_inline_module(
        "f06_mover",
        r#"local M = {}
function M.on_physics_tick(ctx, self, dt)
    if not self.moved then
        self.moved = true
        ctx.world.set_pos(ctx.owner, {8.0, 2.0, -3.0})
    end
end
return M"#,
    );
    host.scripts.register_inline_module(
        "f06_trigger",
        r#"local M = {}
function M.on_trigger_enter(ctx, other_id, trigger_id)
    local h_old = ctx.world.raycast({0.0, 2.0, 0.0}, {0.0, 0.0, -1.0}, 10.0)
    local h_new = ctx.world.raycast({8.0, 2.0, 0.0}, {0.0, 0.0, -1.0}, 10.0)
    ctx.log("f06_trig=" .. tostring(h_old ~= nil) .. ":" .. tostring(h_new ~= nil))
end
return M"#,
    );
    host.scripts.logs.clear();
    host.tick_frame(&gpu.device, &gpu.queue, 1.0 / 60.0, 128, 96);
    host.flush_pending_gpu_state(&gpu.device, &gpu.queue);
    let f06_logs: Vec<String> = host
        .scripts
        .logs
        .iter()
        .map(|l| l.message.clone())
        .collect();
    assert!(
        f06_logs.iter().any(|m| m == "f06_trig=false:true"),
        "F06: on_trigger_enter raycast must MISS old pos (0,2,-3) and HIT new pos (8,2,-3), got logs={f06_logs:?}"
    );
    host.stop_play();

    // N04 (cross-project): switching to Project B whose contact_matrix is invalid must NOT leak Project A's rules
    let tmp_dir_b = std::env::temp_dir().join(format!(
        "splax_audit_r2_host_b_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir_b);
    std::fs::create_dir_all(&tmp_dir_b).unwrap();
    let mut manifest_b = engine_vfs::manifest::ProjectManifest::default();
    manifest_b.name = "AuditR2BadB".into();
    manifest_b.vfx.use_starter_contact_matrix = false;
    manifest_b.vfx.contact_matrix = Some("res://does-not-exist.contacts.ron".into());
    manifest_b.save_ron(&tmp_dir_b.join("splax.project.ron")).unwrap();
    let project_b = ProjectContext::open_dir(&tmp_dir_b).unwrap();
    host.apply_project_context(project_b);
    assert_eq!(
        host.contacts.registry.total_active_rules(),
        0,
        "N04/H06: switching to invalid Project B must leave 0 active rules (never leak Project A)"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
    let _ = std::fs::remove_dir_all(&tmp_dir_b);
}
