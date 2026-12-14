//! Runtime Terrain Bridge (`terrain_bridge.rs`):
//! Synchronizes active `TerrainComp` entities into the shared `GpuTerrainField`
//! (supporting O(brush_area) incremental `DirtyRect` texture updates) and dispatches
//! `GpuTerrainClipmap` concentric-ring splat generation for `TerrainRenderMode::GpuClipmapSplats`.

use crate::host::EngineHost;
use engine_ecs::components::{EffectiveActive, EntityId, GlobalTransform};
use engine_gpu::terrain_clipmap::{ClipmapBiomeGpu, TerrainClipmapDispatchParams};
use engine_gpu::terrain_field::TerrainFieldUpload;
use engine_terrain::{TerrainComp, TerrainRenderMode};
use glam::{Mat4, Vec3};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

impl EngineHost {
    /// Synchronize the primary active `TerrainComp` into `self.gpu_terrain_field` (shared by
    /// GPU Clipmap terrain, Water System, Wave Particles & MPM) and dispatch `GpuTerrainClipmap`
    /// if `render_mode == TerrainRenderMode::GpuClipmapSplats`.
    pub(crate) fn sync_and_dispatch_gpu_terrain(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera_pos: Vec3,
    ) {
        // Locate primary active TerrainComp in the active world (Play if playing, else Edit).
        let terrain_info: Option<(EntityId, Mat4)> = {
            let world = self.active_world();
            world
                .ecs
                .query::<(&EntityId, &EffectiveActive, &GlobalTransform, &TerrainComp)>()
                .iter()
                .filter_map(|(_, (&id, &eff, &gt, _))| eff.0.then_some((id, gt.0)))
                .min_by_key(|(id, _)| id.0)
        };

        let Some((tid, global)) = terrain_info else {
            if self.gpu_terrain_field.is_valid() {
                self.gpu_terrain_field.clear(queue);
                self.cached_terrain_field_sig = 0;
            }
            return;
        };

        // Compute lightweight structural signature + extract incremental dirty rect if any.
        let mut needs_full_upload = false;
        let mut pending_rect = None;
        let mut render_mode = TerrainRenderMode::StaticBakedSplats;
        let mut clipmap_cfg = engine_terrain::TerrainClipmapConfig::default();
        let mut tiled_cfg_opt: Option<engine_terrain::TiledTerrainConfig> = None;
        let mut gen_cfg_for_tiled = engine_terrain::TerrainGenConfig::default();
        let mut biomes_for_tiled: Vec<engine_terrain::BiomeLayer> = Vec::new();
        let mut splat_scale = 0.96f32;
        let mut contour_enabled = true;
        let mut contour_step = 0.45f32;
        let mut outline_group_id = 1u16;
        let mut biomes_gpu: Vec<ClipmapBiomeGpu> = Vec::new();
        let mut field_sig = 0u64;

        {
            let world = self.play_world.as_mut().unwrap_or(&mut self.state.world);
            if let Some(e) = world.hecs_entity(tid) {
                if let Ok(mut tc) = world.ecs.get::<&mut TerrainComp>(e) {
                    render_mode = tc.config.render_mode;
                    clipmap_cfg = tc.config.clipmap.sanitized();
                    tiled_cfg_opt = tc.config.tiled.as_ref().map(|t| t.sanitized());
                    if tiled_cfg_opt.is_some() {
                        gen_cfg_for_tiled = tc.config.sanitized();
                        biomes_for_tiled = tc.effective_biomes_slice().to_vec();
                    }
                    splat_scale = tc.config.splat_scale;
                    contour_enabled = tc.config.contour_enabled;
                    contour_step = tc.config.contour_step;
                    outline_group_id = tc.config.outline_group_id;

                    let mut h = DefaultHasher::new();
                    tid.0.hash(&mut h);
                    tc.bake_style_salt().hash(&mut h);
                    tc.config.grid_x.hash(&mut h);
                    tc.config.grid_z.hash(&mut h);
                    tc.config.cell_size.to_bits().hash(&mut h);
                    tc.config.seed.hash(&mut h);
                    tc.splines.len().hash(&mut h);
                    tc.height_deltas.len().hash(&mut h);
                    tc.biome_overrides.len().hash(&mut h);
                    for col in global.to_cols_array() {
                        col.to_bits().hash(&mut h);
                    }
                    field_sig = h.finish().max(1);

                    pending_rect = tc.take_pending_dirty_rect();
                    needs_full_upload = !self.gpu_terrain_field.is_valid()
                        || (pending_rect.is_none() && self.cached_terrain_field_sig != field_sig);

                    if render_mode == TerrainRenderMode::GpuClipmapSplats {
                        for b in tc.effective_biomes_slice().iter().take(16) {
                            biomes_gpu.push(ClipmapBiomeGpu {
                                rgb_noise: [
                                    b.color[0] as f32,
                                    b.color[1] as f32,
                                    b.color[2] as f32,
                                    b.color_noise,
                                ],
                                meta: [b.ramp_id as u32, b.footprint as u32, 0, 0],
                            });
                        }
                    }
                }
            }
        }

        // M1.5: Multi-Tile World Partition Streaming mode (streams resident tiles + stitches virtual Clipmap window)
        if let Some(tcfg) = tiled_cfg_opt {
            self.tiled_terrain_frame = self.tiled_terrain_frame.saturating_add(1);
            let need_init = self
                .tiled_terrain
                .as_ref()
                .map(|tw| tw.config != tcfg || tw.gen_config.seed != gen_cfg_for_tiled.seed)
                .unwrap_or(true);
            if need_init {
                self.tiled_terrain = Some(engine_terrain::TiledHeightfield::new(
                    tcfg.clone(),
                    gen_cfg_for_tiled,
                    biomes_for_tiled,
                ));
                self.cached_terrain_field_sig = 0;
            }
            if let Some(ref mut tw) = self.tiled_terrain {
                let cam_xz = [camera_pos.x, camera_pos.z];
                let vfs = &self.project.vfs;
                let delta = tw.update_resident_ring(cam_xz, self.tiled_terrain_frame, |coord| {
                    let uri = format!("res://assets/terrain/{}", coord.file_name());
                    vfs.read_res_bytes(&uri)
                        .ok()
                        .and_then(|bytes| engine_terrain::TerrainTileData::decode_sterr(&bytes).ok())
                });
                let cell = tcfg.window_world_size / ((tcfg.window_res - 1) as f32);
                let snap = cell * 4.0;
                let snapped_c = [(cam_xz[0] / snap).round() * snap, (cam_xz[1] / snap).round() * snap];
                let window_moved = tw.last_window_center != Some(snapped_c);
                if !self.gpu_terrain_field.is_valid()
                    || !delta.loaded.is_empty()
                    || window_moved
                {
                    let pack = tw.pack_virtual_window(cam_xz);
                    self.gpu_terrain_field.upload_full(
                        device,
                        queue,
                        &TerrainFieldUpload {
                            grid_x: pack.grid_x,
                            grid_z: pack.grid_z,
                            world_min_x: pack.world_min_x,
                            world_min_z: pack.world_min_z,
                            world_size_x: pack.world_size_x,
                            world_size_z: pack.world_size_z,
                            min_y: pack.min_y,
                            max_y: pack.max_y,
                            water_level: pack.water_level,
                            height_normal_rgba: &pack.height_normal_rgba,
                            biome_flow_rgba: &pack.biome_flow_rgba,
                        },
                    );
                    self.cached_terrain_field_sig = field_sig;
                }
            }
        } else if needs_full_upload {
            self.tiled_terrain = None;
            let pack = {
                let world = self.active_world();
                world
                    .hecs_entity(tid)
                    .and_then(|e| world.ecs.get::<&TerrainComp>(e).ok().map(|tc| tc.build_gpu_field_pack(global)))
            };
            if let Some(p) = pack {
                self.gpu_terrain_field.upload_full(
                    device,
                    queue,
                    &TerrainFieldUpload {
                        grid_x: p.grid_x,
                        grid_z: p.grid_z,
                        world_min_x: p.world_min_x,
                        world_min_z: p.world_min_z,
                        world_size_x: p.world_size_x,
                        world_size_z: p.world_size_z,
                        min_y: p.min_y,
                        max_y: p.max_y,
                        water_level: p.water_level,
                        height_normal_rgba: &p.height_normal_rgba,
                        biome_flow_rgba: &p.biome_flow_rgba,
                    },
                );
                self.cached_terrain_field_sig = field_sig;
            }
        } else if let Some(dr) = pending_rect {
            let sub = {
                let world = self.active_world();
                world.hecs_entity(tid).and_then(|e| {
                    world
                        .ecs
                        .get::<&TerrainComp>(e)
                        .ok()
                        .map(|tc| tc.build_gpu_subrect_field(dr, global))
                })
            };
            if let Some(s) = sub {
                self.gpu_terrain_field.upload_dirty_rect(
                    device,
                    queue,
                    s.rect.min_x,
                    s.rect.min_z,
                    s.rect.width(),
                    s.rect.height(),
                    &s.height_normal_rgba,
                    &s.biome_flow_rgba,
                );
                self.cached_terrain_field_sig = field_sig;
            }
        }

        // Dispatch camera-centered GPU Clipmap concentric ring splat emission if enabled.
        if render_mode == TerrainRenderMode::GpuClipmapSplats && self.gpu_terrain_field.is_valid() {
            if let Some(&inst_idx) = self.entity_to_instance.get(&tid) {
                if let Some((slice_offset, slice_capacity)) = self.pool.instance_splat_range(inst_idx) {
                    self.pool.mark_instance_dynamic_shadow(inst_idx);
                    self.pool.flush_dirty_clusters(queue);
                    self.pool.ensure_live_allocated(device, queue);
                    self.pool.use_live = true;
                    self.gpu_terrain_clipmap.dispatch(
                        device,
                        queue,
                        encoder,
                        &self.pool,
                        &self.gpu_terrain_field,
                        &TerrainClipmapDispatchParams {
                            camera_pos: camera_pos.to_array(),
                            slice_offset,
                            slice_capacity,
                            rings: clipmap_cfg.rings,
                            ring_grid: clipmap_cfg.ring_grid,
                            inner_step: clipmap_cfg.inner_step,
                            splat_scale,
                            macro_detail_strength: clipmap_cfg.macro_detail_strength,
                            contour_enabled,
                            contour_step,
                            cliff_fill: clipmap_cfg.cliff_fill,
                            outline_group_id,
                            biomes: biomes_gpu,
                        },
                    );
                }
            }
        }
    }
}
