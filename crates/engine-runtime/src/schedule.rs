use crate::host::EngineHost;
use engine_command::bus::RuntimeHook;
use engine_command::command::SimControl;
use engine_core::dirty::{DirtyFlags, DirtySet};
use engine_physics_mpm::solver::MpmSolver;
use serde::{Deserialize, Serialize};

/// The 6 explicit, strictly ordered stages of CodeClaw Engine's frame & sync pipeline.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScheduleStage {
    Command,
    Hierarchy,
    AssetSync,
    InstanceSync,
    Physics,
    Render,
}

impl ScheduleStage {
    pub const ORDERED: [ScheduleStage; 6] = [
        ScheduleStage::Command,
        ScheduleStage::Hierarchy,
        ScheduleStage::AssetSync,
        ScheduleStage::InstanceSync,
        ScheduleStage::Physics,
        ScheduleStage::Render,
    ];
}

/// Monotonic stage execution counters exposed to observability RPCs and automated zero-rebake assertions.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleMetrics {
    pub command_runs: u64,
    pub hierarchy_runs: u64,
    pub asset_sync_runs: u64,
    pub instance_sync_runs: u64,
    pub physics_runs: u64,
    pub render_runs: u64,
}

/// Unified 6-stage frame & reconciliation scheduler for `EngineHost`:
/// `Command -> Hierarchy -> AssetSync -> InstanceSync -> Physics -> Render`.
#[derive(Clone, Debug, Default)]
pub struct EngineSchedule {
    pub metrics: ScheduleMetrics,
}

impl EngineSchedule {
    pub fn new() -> Self {
        Self::default()
    }

    /// Execute Stages 1..4 (`Command -> Hierarchy -> AssetSync -> InstanceSync`) against `host`.
    pub fn run_sync_stages(
        &mut self,
        host: &mut EngineHost,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        extra_dirty: Option<DirtySet>,
    ) {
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
        for hook in hooks {
            match hook {
                RuntimeHook::SetSimControl(ctrl) => match ctrl {
                    SimControl::Play => host.enter_play(),
                    SimControl::Pause => host.pause_play(),
                    SimControl::Stop | SimControl::Edit => host.stop_play(),
                },
                RuntimeHook::StepSim { frames, dt } => host.step_sim(frames, dt),
                RuntimeHook::ApplyImpulse {
                    pos,
                    impulse,
                    radius,
                } => {
                    host.mpm.queue_impulse(pos, impulse, radius);
                }
            }
        }
        if dirty.is_empty() {
            return;
        }

        // Stage 2: HierarchyStage — guarantee GlobalTransform & EffectiveActive propagation
        if dirty.flags.contains(DirtyFlags::TRANSFORMS)
            || dirty.full_asset_rebuild
            || dirty.needs_asset_sync()
            || dirty.needs_instance_sync()
        {
            host.state.world.rebuild_children_and_transforms();
            self.metrics.hierarchy_runs = self.metrics.hierarchy_runs.saturating_add(1);
        }

        // Stage 3: AssetSyncStage — runs ONLY on structural/geometry/asset changes (or MPM topology edits)
        let has_mpm = MpmSolver::world_has_mpm(&host.state.world);
        let run_asset_sync = dirty.needs_asset_sync()
            || (has_mpm && (dirty.physics_dirty || dirty.needs_instance_sync()))
            || (dirty.needs_instance_sync() && host.entity_to_instance.is_empty());

        if run_asset_sync {
            host.sync_world_to_gpu(device, queue);
            self.metrics.asset_sync_runs = self.metrics.asset_sync_runs.saturating_add(1);
        } else if dirty.needs_instance_sync() {
            // Stage 4: InstanceSyncStage — O(dirty_entities) 96B GPU instance updates (ZERO CPU bakes!)
            host.sync_instances_fast(device, queue);
            self.metrics.instance_sync_runs = self.metrics.instance_sync_runs.saturating_add(1);
        } else if dirty.flags.contains(DirtyFlags::TRANSFORMS) && host.mode.is_playing() {
            // Pure DirectionalLight / Camera edit while playing: refresh play_world live
            // WITHOUT resetting MPM particles or re-copying rest_splats_buf!
            host.play_world = Some(host.state.world.clone_snapshot());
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
    }

    /// Execute Stages 5..6 (`Physics -> Render`) into the frame's shared `CommandEncoder` (zero-copy!).
    pub fn run_gpu_frame_stages(
        &mut self,
        host: &mut EngineHost,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        output_view: &wgpu::TextureView,
    ) {
        // Ensure any pending dirty edits are reconciled before GPU dispatch
        if !host.state.dirty.is_empty() || !host.state.pending_runtime_hooks.is_empty() {
            self.run_sync_stages(host, device, queue, None);
        }

        // Stage 5: PhysicsStage — unified WGSL MLS-MPM / Rigid / Cloth substeps
        let stepped = host.encode_physics_stage(device, queue, encoder);
        if stepped {
            self.metrics.physics_runs = self.metrics.physics_runs.saturating_add(1);
        }

        // Stage 6: RenderStage — 4-pass WebGPU Pixel Gaussian Splat pipeline
        host.encode_render_stage(device, queue, encoder, output_view);
        self.metrics.render_runs = self.metrics.render_runs.saturating_add(1);
    }
}
