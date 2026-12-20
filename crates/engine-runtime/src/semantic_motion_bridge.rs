//! Runtime bridge connecting `SemanticMotionComp` ECS entities to `GpuSemanticMotion`.
//! Supports both Play mode and `preview_in_edit` live Edit-mode micro-motion preview,
//! with zero-copy `Edit <-> Play <-> Stop` rollback via `GpuSplatPool::rest_splats_buf`.

use crate::host::EngineHost;
use engine_ecs::components::{EffectiveActive, EntityId, GlobalTransform};
use engine_gpu::semantic_motion::{SemanticMotionEntityBinding, SemanticMotionFrameParams};
use engine_splat::SemanticMotionComp;
use engine_splat::types::SplatGpu;

impl EngineHost {
    /// Scan the active world for entities carrying `SemanticMotionComp` via sparse `hecs` query
    /// and upload GPU bindings, pre-resolving direct `rule_idx` and filtering static splats
    /// whenever authoritative `rest_splats` are resident in `self.pool_splats_cpu`.
    pub fn sync_semantic_motion_bindings(&mut self, device: &wgpu::Device) {
        let use_cpu_rest = self.mpm.particle_count() == 0
            && self.pool.base_splat_count > 0
            && self.pool_splats_cpu.len() >= self.pool.base_splat_count as usize;
        self.sync_semantic_motion_bindings_inner(device, use_cpu_rest, None);
    }

    /// Explicit-splat variant for callers (including MPM assembly) that already hold the fresh
    /// `rest_splats` slice before assigning `self.pool_splats_cpu`.
    pub fn sync_semantic_motion_bindings_with_splats(
        &mut self,
        device: &wgpu::Device,
        rest_splats: &[SplatGpu],
    ) {
        self.sync_semantic_motion_bindings_inner(device, false, Some(rest_splats));
    }

    fn sync_semantic_motion_bindings_inner(
        &mut self,
        device: &wgpu::Device,
        use_pool_splats_cpu: bool,
        explicit_rest_splats: Option<&[SplatGpu]>,
    ) {
        let is_playing = self.mode.is_playing();
        let skin_slices = self.skinner.slices();
        let mut any_handed_to_skinning = false;
        let mut bindings: Vec<SemanticMotionEntityBinding> = {
            let world = self.active_world();
            world
                .ecs
                .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &SemanticMotionComp)>()
                .iter()
                .filter_map(|(_, (&id, &eff, &gt, sm))| {
                    if !eff.0 || !sm.enabled || sm.rules.is_empty() {
                        return None;
                    }
                    if !is_playing && !sm.preview_in_edit {
                        return None;
                    }
                    let &inst_idx = self.entity_to_instance.get(&id)?;
                    let (splat_start, splat_count) = self.pool.base_instance_range(inst_idx)?;
                    let splat_end = splat_start.saturating_add(splat_count);
                    let owned_by_skin = skin_slices.iter().any(|sl| {
                        let sl_end = sl.splat_offset.saturating_add(sl.splat_count);
                        sl.entity_id == id.0
                            || (splat_start < sl_end && sl.splat_offset < splat_end)
                    });
                    if owned_by_skin {
                        any_handed_to_skinning = true;
                        log::warn!(
                            "[skinning] Entity #{} has both GPU-skinned SkeletonComp and SemanticMotionComp; GPU skinning owns splat range [{}..{}) (skipping semantic motion)",
                            id.0,
                            splat_start,
                            splat_end
                        );
                        return None;
                    }
                    Some(SemanticMotionEntityBinding {
                        entity_id: id.0,
                        model: gt.0,
                        splat_start,
                        splat_count,
                        rules: sm.rules.clone(),
                    })
                })
                .collect()
        };
        bindings.sort_unstable_by_key(|b| b.entity_id);

        if bindings.is_empty() {
            if any_handed_to_skinning {
                // Handed over to GPU skinning: clear directly so semantic_motion never runs a
                // post-skinning restore-to-rest pass over the skinned splat range!
                self.gpu_semantic_motion.clear();
            } else if self.gpu_semantic_motion.is_active() {
                self.gpu_semantic_motion.deactivate();
            } else {
                self.gpu_semantic_motion.clear();
            }
        } else if let Some(rest) = explicit_rest_splats {
            self.gpu_semantic_motion
                .set_bindings_with_splats(device, &bindings, rest);
        } else if use_pool_splats_cpu {
            self.gpu_semantic_motion.set_bindings_with_splats(
                device,
                &bindings,
                &self.pool_splats_cpu,
            );
        } else {
            self.gpu_semantic_motion.set_bindings(device, &bindings);
        }
    }

    /// Encode the GPU Semantic Multi-Mode Micro-Motion compute pre-pass (`rest_splats -> live_splats`
    /// + exact per-splat `motion_delta_buf`). Returns `true` if the pass was dispatched.
    pub fn encode_semantic_motion_pass(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        dt: f32,
        sim_time: f32,
    ) -> bool {
        if !self.gpu_semantic_motion.needs_dispatch() {
            return false;
        }
        self.pool.ensure_live_allocated(device, queue);
        if self.gpu_semantic_motion.is_active() {
            self.pool.use_live = true;
        }
        let cfg = &self.wind_state.config;
        let params = SemanticMotionFrameParams {
            origin_min: self.wind_state.origin_min().to_array(),
            voxel_size: cfg.voxel_size,
            grid_dims: cfg.grid_dims,
            dt: dt.clamp(1.0 / 240.0, 0.05),
            global_direction: cfg.global_direction,
            global_speed: cfg.global_speed,
            sim_time,
            gust_strength: cfg.gust_strength,
            gust_frequency: cfg.gust_frequency,
            gust_wavelength: cfg.gust_wavelength,
        };
        self.gpu_semantic_motion.dispatch(
            device,
            queue,
            encoder,
            &self.pool,
            &self.gpu_wind,
            &params,
        );
        true
    }
}
