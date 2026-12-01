use crate::host::EngineHost;
use engine_command::bus::RuntimeHook;
use engine_command::command::SimControl;
use engine_core::dirty::{DirtyFlags, DirtySet};
use engine_physics_mpm::solver::MpmSolver;
use serde::{Deserialize, Serialize};

/// The 7 explicit, strictly ordered stages of CodeClaw Engine's frame & sync pipeline:
/// `Command -> ScriptAndGas -> Hierarchy -> AssetSync -> InstanceSync -> Physics -> Render`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScheduleStage {
    Command,
    ScriptAndGas,
    Hierarchy,
    AssetSync,
    InstanceSync,
    Physics,
    Render,
}

impl ScheduleStage {
    pub const ORDERED: [ScheduleStage; 7] = [
        ScheduleStage::Command,
        ScheduleStage::ScriptAndGas,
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
    pub hierarchy_runs: u64,
    pub asset_sync_runs: u64,
    pub instance_sync_runs: u64,
    pub physics_runs: u64,
    pub render_runs: u64,
}

/// Unified 7-stage frame & reconciliation scheduler for `EngineHost`.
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
                            // Immediately restore Edit GPU visuals if Play scripts modified them, so any
                            // subsequent Play/GAS hook in the same batch starts from clean Edit buffers!
                            if host.state.dirty.full_asset_rebuild {
                                host.state.dirty.full_asset_rebuild = false;
                                host.sync_world_to_gpu(device, queue);
                                self.metrics.asset_sync_runs =
                                    self.metrics.asset_sync_runs.saturating_add(1);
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
        if dirty.is_empty() {
            return Ok(hook_status);
        }

        // Stage 3: HierarchyStage — guarantee GlobalTransform & EffectiveActive propagation
        if dirty.flags.contains(DirtyFlags::TRANSFORMS)
            || dirty.full_asset_rebuild
            || dirty.needs_asset_sync()
            || dirty.needs_instance_sync()
        {
            host.state.world.rebuild_children_and_transforms();
            self.metrics.hierarchy_runs = self.metrics.hierarchy_runs.saturating_add(1);
        }

        // Stage 4: AssetSyncStage — runs ONLY on structural/geometry/asset changes (or MPM topology edits)
        let has_mpm = MpmSolver::world_has_mpm(&host.state.world);
        let run_asset_sync = dirty.needs_asset_sync()
            || (has_mpm && (dirty.physics_dirty || dirty.needs_instance_sync()))
            || (dirty.needs_instance_sync() && host.entity_to_instance.is_empty());

        if run_asset_sync {
            host.sync_world_to_gpu(device, queue);
            self.metrics.asset_sync_runs = self.metrics.asset_sync_runs.saturating_add(1);
        } else if dirty.needs_instance_sync() {
            // Stage 5: InstanceSyncStage — O(dirty_entities) 96B GPU instance updates (ZERO CPU bakes!)
            host.sync_instances_fast(device, queue);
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
            let (vw, vh) = host.last_viewport_size();
            host.renderer.ensure_virtual_size(
                device,
                vw,
                vh,
                host.state.settings.pixel_scale,
            );
        }
        if dirty.flags.contains(DirtyFlags::FRAME_CAMERA) {
            host.state
                .camera
                .frame_bounds(host.state.scene_center(), host.state.scene_radius());
        }
        Ok(hook_status)
    }

    /// Execute Play-mode runtime stages (`ScriptAndGas -> Physics -> Render`) into the frame's shared `CommandEncoder`.
    pub fn run_gpu_frame_stages(
        &mut self,
        host: &mut EngineHost,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
    ) {
        // Ensure any pending dirty edits or runtime hooks are reconciled before stepping
        if !host.state.dirty.is_empty() || !host.state.pending_runtime_hooks.is_empty() {
            let _ = self.run_sync_stages(host, device, queue, None);
        }

        // Stage 2: ScriptAndGasStage — advance Luau scripts, GAS Effects/Tags, & coroutine AbilityTasks
        // Runs BEFORE PhysicsStage so ability impulses execute on GPU MPM in the exact same frame!
        let script_ran = host.run_script_and_gas_ticks(device, queue);
        if script_ran {
            self.metrics.script_gas_runs = self.metrics.script_gas_runs.saturating_add(1);
        }

        // Stage 6: PhysicsStage — unified WGSL MLS-MPM / Rigid / Cloth substeps
        let stepped = host.encode_physics_stage(device, queue, encoder);
        if stepped {
            self.metrics.physics_runs = self.metrics.physics_runs.saturating_add(1);
        }

        // Stage 7: RenderStage — 4-pass WebGPU Pixel Gaussian Splat pipeline
        host.encode_render_stage(device, queue, encoder, output_view);
        self.metrics.render_runs = self.metrics.render_runs.saturating_add(1);
    }
}
