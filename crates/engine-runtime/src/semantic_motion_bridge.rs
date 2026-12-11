//! Runtime bridge connecting `SemanticMotionComp` ECS entities to `GpuSemanticMotion`.
//! Supports both Play mode and `preview_in_edit` live Edit-mode micro-motion preview,
//! with zero-copy `Edit <-> Play <-> Stop` rollback via `GpuSplatPool::rest_splats_buf`.

use crate::host::EngineHost;
use engine_ecs::components::{GlobalTransform, Transform};
use engine_gpu::semantic_motion::{SemanticMotionEntityBinding, SemanticMotionFrameParams};
use engine_splat::SemanticMotionComp;
use glam::Mat4;

impl EngineHost {
    /// Scan the active world for entities carrying `SemanticMotionComp` and upload GPU bindings.
    pub fn sync_semantic_motion_bindings(&mut self, device: &wgpu::Device) {
        let is_playing = self.mode.is_playing();
        let world = self.active_world();
        let mut bindings: Vec<SemanticMotionEntityBinding> = Vec::new();

        for &id in world.entity_ids() {
            if !world.is_effective_active(id) {
                continue;
            }
            let Some(e) = world.hecs_entity(id) else {
                continue;
            };
            let Ok(sm) = world.ecs.get::<&SemanticMotionComp>(e) else {
                continue;
            };
            if !sm.enabled || sm.rules.is_empty() {
                continue;
            }
            if !is_playing && !sm.preview_in_edit {
                continue;
            }
            let Some(&inst_idx) = self.entity_to_instance.get(&id) else {
                continue;
            };
            let Some((splat_start, splat_count)) = self.pool.base_instance_range(inst_idx) else {
                continue;
            };
            let model = world
                .ecs
                .get::<&GlobalTransform>(e)
                .map(|g| g.0)
                .or_else(|_| world.ecs.get::<&Transform>(e).map(|t| t.to_mat4()))
                .unwrap_or(Mat4::IDENTITY);
            bindings.push(SemanticMotionEntityBinding {
                entity_id: id.0,
                model,
                splat_start,
                splat_count,
                rules: sm.rules.clone(),
            });
        }

        if bindings.is_empty() {
            if self.gpu_semantic_motion.is_active() {
                self.gpu_semantic_motion.deactivate();
            } else {
                self.gpu_semantic_motion.clear();
            }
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
