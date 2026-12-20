use crate::host::EngineHost;
use crate::mpm_builder::world_has_mpm;
use engine_anim::{BoneSocketComp, SkeletonComp};
use engine_audio::AudioBankComp;
use engine_command::bus::RuntimeHook;
use engine_command::command::SimControl;
use engine_core::dirty::{DirtyFlags, DirtySet};
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{
    ClothSheetComp, ColliderLayerComp, EntityId, ForceFieldComp, MpmBodyComp, SplatAssetRefComp,
};
use engine_ecs::world::GameWorld;
use engine_splat::ProceduralSdfComp;
use engine_splat::proc_generators::{
    ArchBuildComp, CableAndClothComp, GeoFormComp, VegetationComp,
};
use engine_splat::sprite_extrude::SpriteExtrudeComp;
use engine_terrain::TerrainComp;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// The 8 explicit, strictly ordered stages of SplaX Engine's frame & sync pipeline:
/// `Command -> ScriptAndGas -> Animation -> Hierarchy -> AssetSync -> InstanceSync -> Physics -> Render`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScheduleStage {
    Command,
    ScriptAndGas,
    Animation,
    Hierarchy,
    AssetSync,
    InstanceSync,
    Physics,
    Render,
}

impl ScheduleStage {
    pub const ORDERED: [ScheduleStage; 8] = [
        ScheduleStage::Command,
        ScheduleStage::ScriptAndGas,
        ScheduleStage::Animation,
        ScheduleStage::Hierarchy,
        ScheduleStage::AssetSync,
        ScheduleStage::InstanceSync,
        ScheduleStage::Physics,
        ScheduleStage::Render,
    ];
}

/// Monotonic stage execution counters exposed to observability RPCs and automated assertions.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleMetrics {
    pub command_runs: u64,
    pub script_gas_runs: u64,
    pub animation_runs: u64,
    pub hierarchy_runs: u64,
    pub asset_sync_runs: u64,
    pub instance_sync_runs: u64,
    pub physics_runs: u64,
    pub render_runs: u64,
}

/// Unified 8-stage frame & reconciliation scheduler for `EngineHost`.
#[derive(Clone, Debug, Default)]
pub struct EngineSchedule {
    pub metrics: ScheduleMetrics,
}

impl EngineSchedule {
    pub fn new() -> Self {
        Self::default()
    }

    /// Execute Command/Sync stages (`Command -> Hierarchy -> AssetSync -> InstanceSync`) against `host`.
    /// Returns `Ok(Some(hook_status_message))` when a runtime hook produced a specific status message,
    /// or `Err(msg)` when a runtime GAS/Script hook failed (propagating cleanly to RPC/CLI!).
    pub fn run_sync_stages(
        &mut self,
        host: &mut EngineHost,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        extra_dirty: Option<DirtySet>,
    ) -> Result<Option<String>, String> {
        // Stage 1: CommandStage — drain runtime hooks & collect accumulated fine-grained DirtySet
        let mut dirty = std::mem::take(&mut host.state.dirty);
        if let Some(ref extra) = extra_dirty {
            dirty.merge(extra);
        }
        let hooks: Vec<RuntimeHook> = host.state.pending_runtime_hooks.drain(..).collect();
        let has_hooks = !hooks.is_empty();
        if has_hooks || !dirty.is_empty() {
            self.metrics.command_runs = self.metrics.command_runs.saturating_add(1);
        }
        let mut hook_status: Option<String> = None;
        for hook in hooks {
            let hook_res: Result<Option<String>, String> = match hook {
                RuntimeHook::SetSimControl(ctrl) => {
                    match ctrl {
                        SimControl::Play => host.enter_play(),
                        SimControl::Pause => host.pause_play(),
                        SimControl::Stop | SimControl::Edit => {
                            host.stop_play();
                            // Immediately restore Edit GPU visuals if Play scripts/animations modified them,
                            // so any subsequent Play/GAS hook in the same batch starts from clean Edit buffers!
                            if host.state.dirty.full_asset_rebuild {
                                host.state.dirty.full_asset_rebuild = false;
                                host.pending_mpm_rest_instance_restore = false;
                                host.sync_world_to_gpu(device, queue);
                                self.metrics.asset_sync_runs =
                                    self.metrics.asset_sync_runs.saturating_add(1);
                            } else if host.pending_mpm_rest_instance_restore {
                                host.pending_mpm_rest_instance_restore = false;
                                host.restore_mpm_rest_instances_o1(device, queue);
                                self.metrics.instance_sync_runs =
                                    self.metrics.instance_sync_runs.saturating_add(1);
                            } else if host.state.dirty.needs_instance_sync() {
                                host.state.dirty.clear();
                                host.sync_instances_fast(device, queue);
                                self.metrics.instance_sync_runs =
                                    self.metrics.instance_sync_runs.saturating_add(1);
                            }
                        }
                    }
                    Ok(Some(host.status_message.clone()))
                }
                RuntimeHook::StepSim { frames, dt } => {
                    host.step_sim(frames, dt);
                    Ok(None)
                }
                RuntimeHook::ApplyImpulse {
                    pos,
                    impulse,
                    radius,
                } => {
                    host.mpm.queue_impulse(pos, impulse, radius);
                    Ok(None)
                }
                RuntimeHook::GasActivateAbility {
                    entity,
                    ability_id,
                    target,
                } => host
                    .handle_gas_activate_ability(device, queue, entity, &ability_id, target)
                    .map(Some),
                RuntimeHook::GasCancelAbilities { entity, tags } => host
                    .handle_gas_cancel_abilities(device, queue, entity, &tags)
                    .map(Some),
                RuntimeHook::GasApplyEffect {
                    source,
                    target,
                    effect,
                    set_by_caller,
                } => host
                    .handle_gas_apply_effect(
                        device,
                        queue,
                        source,
                        target,
                        effect,
                        set_by_caller,
                    )
                    .map(Some),
                RuntimeHook::GasAddTag { entity, tag } => host
                    .handle_gas_add_tag(device, queue, entity, &tag)
                    .map(Some),
                RuntimeHook::GasRemoveTag { entity, tag } => host
                    .handle_gas_remove_tag(entity, &tag)
                    .map(Some),
                RuntimeHook::GasSendEvent { event } => {
                    Ok(Some(host.handle_gas_send_event(event)))
                }
                RuntimeHook::ScriptReload { module } => host
                    .handle_script_reload(module.as_deref())
                    .map(Some),
                RuntimeHook::AnimPlay {
                    entity,
                    clip_or_state,
                    crossfade,
                } => host
                    .handle_anim_play(entity, &clip_or_state, crossfade)
                    .map(Some),
                RuntimeHook::AnimPlayLayer {
                    entity,
                    layer_name,
                    clip_name,
                    mask,
                    mode,
                    blend_in,
                    blend_out,
                    looping,
                } => host
                    .handle_anim_play_layer(
                        entity,
                        &layer_name,
                        &clip_name,
                        mask,
                        mode,
                        blend_in,
                        blend_out,
                        looping,
                    )
                    .map(Some),
                RuntimeHook::AnimSetParam {
                    entity,
                    param,
                    value,
                } => host
                    .handle_anim_set_param(entity, &param, value)
                    .map(Some),
                RuntimeHook::AnimScrub {
                    entity,
                    clip_or_state,
                    time,
                } => {
                    let clean_t = if time.is_finite() { time.max(0.0) } else { 0.0 };
                    host.scrub_entity_animation(
                        device,
                        queue,
                        entity,
                        clip_or_state.as_deref(),
                        clean_t,
                    )
                    .map(|()| Some(format!("Scrubbed entity #{} to t={clean_t:.3}s", entity.0)))
                }
                RuntimeHook::TerrainAddTrail {
                    pos_xz,
                    channel,
                    radius,
                    strength,
                } => host
                    .inject_play_terrain_trail(pos_xz[0], pos_xz[1], channel, radius, strength)
                    .map(Some),
                RuntimeHook::ChemistryInject {
                    entity,
                    pos_xz,
                    radius,
                    element,
                    strength,
                } => host
                    .handle_chemistry_inject(device, queue, entity, pos_xz, radius, element, strength)
                    .map(Some),
                RuntimeHook::ChemistryStep { steps, dt } => host
                    .handle_chemistry_step(device, queue, steps, dt.unwrap_or(1.0 / 60.0))
                    .map(Some),
                RuntimeHook::DestructBlast {
                    entity,
                    world_center,
                    radius,
                    power,
                } => host
                    .handle_destruct_blast(device, queue, entity, world_center, radius, power)
                    .map(Some),
                RuntimeHook::NavBake { entity } => host.handle_nav_bake(entity).map(Some),
                RuntimeHook::NavSetGoal { entity, goal } => {
                    host.handle_nav_set_goal(entity, goal).map(Some)
                }
                RuntimeHook::CharMove {
                    entity,
                    wish_xz,
                    jump,
                    sprint,
                    duration,
                } => host
                    .handle_char_move(entity, wish_xz, jump, sprint, duration)
                    .map(Some),
                RuntimeHook::CharTeleport { entity, pos } => host
                    .handle_char_teleport(device, queue, entity, pos)
                    .map(Some),
                RuntimeHook::AudioPostEvent { event, entity, pos } => host
                    .handle_audio_post_event(&event, entity, pos)
                    .map(Some),
                RuntimeHook::AudioStopAll => {
                    host.audio.stop_all();
                    Ok(Some("Stopped all audio voices".to_string()))
                }
                RuntimeHook::AudioSetRtpc {
                    name,
                    value,
                    entity,
                } => host
                    .audio
                    .set_rtpc(&name, value, entity.map(|e| e.0))
                    .map(|()| Some(format!("Audio RTPC '{name}' = {value:.3}"))),
                RuntimeHook::AudioSetSwitch {
                    group,
                    state,
                    entity,
                } => host
                    .audio
                    .set_switch(&group, &state, entity.0)
                    .map(|()| Some(format!("Audio Switch '{group}' = '{state}' on #{}", entity.0))),
                RuntimeHook::AudioSetState { group, state } => host
                    .audio
                    .set_state(&group, &state)
                    .map(|()| Some(format!("Audio State '{group}' = '{state}'"))),
                RuntimeHook::AudioLoadBank { bank } => host
                    .audio
                    .load_bank(&bank)
                    .map(|()| Some(format!("Loaded SoundBank '{bank}'"))),
                RuntimeHook::AudioUnloadBank { bank } => host
                    .audio
                    .unload_bank(&bank)
                    .map(|()| Some(format!("Unloaded SoundBank '{bank}'"))),
                RuntimeHook::AudioBusSet {
                    bus,
                    volume_db,
                    mute,
                    solo,
                    bypass_fx,
                } => host
                    .audio
                    .set_bus_params(&bus, volume_db, mute, solo, bypass_fx)
                    .map(|()| Some(format!("Updated audio bus '{bus}'"))),
                RuntimeHook::AudioSwitchBackend { backend } => {
                    let (root, prof_en, prof_port) = host
                        .active_world()
                        .entity_ids()
                        .iter()
                        .copied()
                        .find_map(|id| {
                            if !host.active_world().is_effective_active(id) {
                                return None;
                            }
                            let e = host.active_world().hecs_entity(id)?;
                            let b = host
                                .active_world()
                                .ecs
                                .get::<&AudioBankComp>(e)
                                .ok()?;
                            Some((
                                b.soundbanks_root.clone(),
                                b.profiler_enabled,
                                b.profiler_port,
                            ))
                        })
                        .unwrap_or_else(|| (String::new(), false, 24024));
                    host.audio.select_backend(backend, &root, prof_en, prof_port);
                    Ok(Some(format!(
                        "Audio backend: {}",
                        host.audio.active_backend.label()
                    )))
                }
            };
            match hook_res {
                Ok(Some(msg)) => hook_status = Some(msg),
                Ok(None) => {}
                Err(err) => {
                    // Preserve any already-committed `state.world` dirty flags from a mixed batch!
                    host.state.dirty.merge(&dirty);
                    return Err(err);
                }
            }
        }
        // Merge any remaining dirty bits raised by hooks
        if !host.state.dirty.is_empty() {
            let hook_dirty = std::mem::take(&mut host.state.dirty);
            dirty.merge(&hook_dirty);
        }
        if host.pending_mpm_rest_instance_restore && !dirty.needs_asset_sync() {
            host.pending_mpm_rest_instance_restore = false;
            host.restore_mpm_rest_instances_o1(device, queue);
            self.metrics.instance_sync_runs = self.metrics.instance_sync_runs.saturating_add(1);
        } else if dirty.needs_asset_sync() {
            host.pending_mpm_rest_instance_restore = false;
        }
        if dirty.is_empty() {
            return Ok(hook_status);
        }

        // Stage 4: HierarchyStage — guarantee GlobalTransform & EffectiveActive propagation,
        // and reconcile Edit-mode Skeleton/BoneSocket attachments before GPU sync.
        if dirty.flags.contains(DirtyFlags::TRANSFORMS)
            || dirty.full_asset_rebuild
            || dirty.needs_asset_sync()
            || dirty.needs_instance_sync()
        {
            host.state.world.rebuild_children_and_transforms();
            if !host.mode.is_playing() {
                let driven = host.sync_edit_mode_skeleton_attachments_ids();
                if !driven.is_empty() {
                    for eid in driven {
                        dirty.dirty_instances.insert(eid.0);
                    }
                    self.metrics.animation_runs = self.metrics.animation_runs.saturating_add(1);
                }
            }
            self.metrics.hierarchy_runs = self.metrics.hierarchy_runs.saturating_add(1);
        }

        // Stage 5: AssetSyncStage — runs ONLY on structural/geometry/asset changes (or MPM-affecting edits)
        let has_mpm = world_has_mpm(&host.state.world);
        let mpm_instance_needs_rebuild = has_mpm
            && dirty.needs_instance_sync()
            && (dirty.physics_dirty
                || (dirty.dirty_instances.is_empty() && dirty.dirty_materials.is_empty())
                || dirty_instances_affect_mpm(
                    &host.state.world,
                    &host.entity_to_instance,
                    &dirty.dirty_instances,
                ));
        let run_asset_sync = dirty.needs_asset_sync()
            || (has_mpm && dirty.physics_dirty)
            || mpm_instance_needs_rebuild
            || (dirty.needs_instance_sync() && host.entity_to_instance.is_empty());

        if run_asset_sync {
            host.sync_world_to_gpu(device, queue);
            self.metrics.asset_sync_runs = self.metrics.asset_sync_runs.saturating_add(1);
        } else if dirty.needs_instance_sync() {
            // Stage 6: InstanceSyncStage — O(dirty_entities) 96B GPU instance / 64B material updates (ZERO CPU bakes!)
            let has_unscoped_flag = (dirty.flags.contains(DirtyFlags::SYNC_INSTANCES)
                && dirty.dirty_instances.is_empty()
                && dirty.dirty_materials.is_empty())
                || (dirty.flags.contains(DirtyFlags::MATERIALS) && dirty.dirty_materials.is_empty());
            if !has_unscoped_flag
                && (!dirty.dirty_instances.is_empty() || !dirty.dirty_materials.is_empty())
            {
                host.sync_instances_dirty(
                    device,
                    queue,
                    &dirty.dirty_instances,
                    &dirty.dirty_materials,
                );
            } else {
                host.sync_instances_fast(device, queue);
            }
            self.metrics.instance_sync_runs = self.metrics.instance_sync_runs.saturating_add(1);
        } else if dirty.flags.contains(DirtyFlags::TRANSFORMS) && host.mode.is_playing() {
            // Pure DirectionalLight / Camera edit while playing: sync ONLY light/camera entities
            // into play_world so live GAS state, Luau coroutines, and MPM particles are preserved!
            host.sync_light_and_camera_to_play_world();
        }

        // Render-side state reconciliation (palette, virtual canvas resolution, camera framing)
        if dirty.flags.contains(DirtyFlags::UPDATE_PALETTE) {
            host.renderer.update_palette(
                queue,
                host.state.active_palette(),
                host.state.settings.use_color_ramps,
            );
        }
        if dirty.flags.contains(DirtyFlags::VIRTUAL_SIZE) {
            // Only resize Primary using Primary's own physical render dimensions (never Runtime's
            // gameplay dimensions!) so unequal-size dual-viewport Play frames never clear Scene history.
            let (pw, ph) = host.primary_render_size();
            host.renderer.ensure_virtual_size_for(
                device,
                engine_render::ViewportId::Primary,
                pw,
                ph,
                host.state.settings.effective_pixel_scale(),
            );
        }
        if dirty.flags.contains(DirtyFlags::FRAME_CAMERA) {
            host.state
                .camera
                .frame_bounds(host.state.scene_center(), host.state.scene_radius());
        }
        Ok(hook_status)
    }

    /// Reconcile dirty state and execute Stage 2 (`ScriptAndGasStage`) before world animation/physics
    /// and before checking which RTT cameras exist (since scripts can trigger `ctx.scene.load`).
    pub(crate) fn run_pre_render_script_stage(
        &mut self,
        host: &mut EngineHost,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        if !host.state.dirty.is_empty()
            || !host.state.pending_runtime_hooks.is_empty()
            || host.pending_mpm_rest_instance_restore
        {
            let _ = self.run_sync_stages(host, device, queue, None);
        }

        // Stage 2: ScriptAndGasStage — advance Luau scripts, GAS Effects/Tags, & coroutine AbilityTasks
        // Runs BEFORE Animation & Physics so ability triggers and impulses execute in the same frame!
        let script_ran = host.run_script_and_gas_ticks(device, queue);
        if script_ran {
            self.metrics.script_gas_runs = self.metrics.script_gas_runs.saturating_add(1);
        }
    }

    /// Execute world-level GPU producer stages (`AnimationCPU -> Cinematics/VFX Overlay -> GPU Deformation -> Physics`)
    /// into `encoder`.
    ///
    /// Ordering contract:
    /// - Stage 3a (CPU Animation) runs BEFORE Stage 3b (VFX/Overlay) so socketed `RibbonTrailComp` &
    ///   `VfxEmitterComp` observe exact post-animation `GlobalTransform`s.
    /// - Stage 3b (VFX/Overlay upload) completes ALL `GpuSplatPool` splat & instance reallocations BEFORE
    ///   Stage 3c encodes GPU skinning/deformation compute passes into `encoder`, preventing orphaned writes
    ///   into pre-growth GPU buffers!
    pub(crate) fn run_pre_render_world_stages(
        &mut self,
        host: &mut EngineHost,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        // Stage 3a: CPU Animation — skeletal clips, state machines, Procedural overrides, IK/Aim/Springs,
        // bound/socketed transforms, MPM kinematic colliders, AnimNotifies, and CPU bone palette updates.
        let anim_cpu_ran = host.step_animation_cpu_stage(device, queue);

        // Stage 3b: Cinematics & VFX Runtime — advance Sequencers, CameraBrain, VfxSimulator,
        // bouncing micro-debris, 3D lightning bolts, and upload unified GPU Live Overlay (all pool growth happens here!).
        host.run_cinematics_and_vfx_stage(device, queue);

        // Stage 3c: GPU Live Deformation — rest->live copy, GPU splat skinning, terrain trails,
        // chemistry surface, wind foliage, semantic motion, and Play-mode incremental paint overlay.
        let anim_gpu_ran = host.encode_gpu_deformation_stage(device, queue, encoder);
        if anim_cpu_ran || anim_gpu_ran {
            self.metrics.animation_runs = self.metrics.animation_runs.saturating_add(1);
        }

        // Stage 7: PhysicsStage — unified WGSL MLS-MPM / Rigid / Cloth substeps
        let stepped = host.encode_physics_stage(device, queue, encoder);
        if stepped {
            self.metrics.physics_runs = self.metrics.physics_runs.saturating_add(1);
        }
    }

    /// Execute Play-mode runtime stages (`ScriptAndGas -> Animation -> Physics -> Render`) into the frame's shared `CommandEncoder`.
    ///
    /// When RTT `CameraComp`s exist in the active world, world producers (skinning, physics, terrain,
    /// water, BVH, 1x fluid sim) and each RTT sub-camera are submitted in strict producer-before-consumer
    /// order BEFORE encoding the Primary viewport into the caller-owned `encoder`.
    pub fn run_gpu_frame_stages(
        &mut self,
        host: &mut EngineHost,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
    ) {
        self.run_pre_render_script_stage(host, device, queue);

        // Determine RTT presence AFTER script-driven scene loads and BEFORE animation encoding
        // so moving geometry and world producers always submit before RTT sub-cameras read them.
        let has_rtt_cameras = host.active_world_has_rtt_cameras();
        if has_rtt_cameras {
            let mut pre_enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("single_view_world_producers_encoder"),
            });
            self.run_pre_render_world_stages(host, device, queue, &mut pre_enc);
            host.encode_single_view_with_rtt_stage(
                device,
                queue,
                pre_enc,
                encoder,
                output_view,
            );
        } else {
            self.run_pre_render_world_stages(host, device, queue, encoder);
            // Stage 8: RenderStage — single-submission WebGPU Pixel Gaussian Splat pipeline
            host.encode_render_stage(device, queue, encoder, output_view);
        }
        self.metrics.render_runs = self.metrics.render_runs.saturating_add(1);
    }
}

/// Returns `true` if any entity in `dirty_instances` (or its descendant subtree) owns MPM/physics
/// simulation or collider topology, or became newly active without an existing GPU instance slot.
/// Pure material edits (`dirty_instances` empty) and non-MPM visual prop/light/camera edits return `false`.
fn dirty_instances_affect_mpm(
    world: &GameWorld,
    entity_to_instance: &HashMap<EntityId, u32>,
    dirty_instances: &HashSet<u64>,
) -> bool {
    if dirty_instances.is_empty() {
        return false;
    }
    let mut stack: Vec<EntityId> = dirty_instances.iter().map(|&id| EntityId(id)).collect();
    let mut visited: HashSet<EntityId> = HashSet::with_capacity(stack.len());
    while let Some(eid) = stack.pop() {
        if !visited.insert(eid) {
            continue;
        }
        let Some(e) = world.hecs_entity(eid) else {
            continue;
        };
        if world.ecs.get::<&MpmBodyComp>(e).is_ok()
            || world.ecs.get::<&ClothSheetComp>(e).is_ok()
            || world.ecs.get::<&ColliderLayerComp>(e).is_ok()
            || world.ecs.get::<&ForceFieldComp>(e).is_ok()
            || world.ecs.get::<&DestructibleVoxelComp>(e).is_ok()
            || world.ecs.get::<&TerrainComp>(e).is_ok()
        {
            return true;
        }
        // Static non-animated ProceduralSdfComp entities act as MPM SDF colliders.
        if world.ecs.get::<&ProceduralSdfComp>(e).is_ok()
            && world.ecs.get::<&SkeletonComp>(e).is_err()
            && world.ecs.get::<&BoneSocketComp>(e).is_err()
        {
            return true;
        }
        // Newly activated renderable entity that was previously omitted from the MPM pool.
        if world.is_entity_effective_active(e) && !entity_to_instance.contains_key(&eid) {
            let has_renderable = world.ecs.get::<&SplatAssetRefComp>(e).is_ok()
                || world.ecs.get::<&SpriteExtrudeComp>(e).is_ok()
                || world.ecs.get::<&VegetationComp>(e).is_ok()
                || world.ecs.get::<&GeoFormComp>(e).is_ok()
                || world.ecs.get::<&ArchBuildComp>(e).is_ok()
                || world.ecs.get::<&CableAndClothComp>(e).is_ok();
            if has_renderable {
                return true;
            }
        }
        for child in world.children_of(eid) {
            stack.push(child);
        }
    }
    false
}
