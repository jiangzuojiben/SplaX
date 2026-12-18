//! Film + Game Cinematic Lighting Harness Runtime Bridge:
//! - One-click Lookdev Calibration Rig (`LGT_Lookdev_Grey18` 18% Matte Grey + `LGT_Lookdev_Chrome` Mirror Chrome)
//! - Deterministic ECS Light Rig structural & game-performance budget audit
//! - Live style-agnostic Lighting QC (`evaluate_lighting_qc`: NaN/dead-frame, LightComplexity,
//!   18% Grey Ball Key-to-Fill, Hero-Background separation, and advisory Color Script drift)
//! - Dailies Review Package auto-generator (3x3 `Lighting` AOV sheet, `LightingOnly` Clay, `Before | After | Diff`)

use crate::host::EngineHost;
use engine_command::LOOKDEV_PROBE_TAG;
use engine_command::command::{CommandSource, EngineCommand};
use engine_command::{is_lighting_entity_in_world, is_lookdev_probe_in_world};
use engine_core::camera::OrbitCamera;
use engine_render_config::render_settings::DebugView;
use engine_ecs::components::{
    DirectionalLightComp, EntityId, GlobalTransform, Name, PointLightComp, RectLightComp,
    SkyLightComp, SpotLightComp, Transform,
};
use engine_ecs::world::{EntityBlueprint, GameWorld};
use engine_render::observability::{
    DebugSheetPreset, LightRigStructuralAudit, LightingQcConfig, LightingQcReport,
    ProjectedEntityRect, compose_before_after_diff_triptych, evaluate_lighting_qc,
    render_debug_contact_sheet, save_rgba8_png,
};
use engine_scene::layout_solver::compute_entity_world_aabb;
use glam::Vec3;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const LOOKDEV_GREY_NAME: &str = "LGT_Lookdev_Grey18";
pub const LOOKDEV_CHROME_NAME: &str = "LGT_Lookdev_Chrome";

/// Count temporary Lookdev calibration probe spheres currently in `world`.
pub fn count_lookdev_probes(world: &GameWorld) -> usize {
    world
        .entity_ids()
        .iter()
        .filter(|&&id| is_lookdev_probe_in_world(world, id))
        .count()
}

/// Build calibrated 18% Matte Grey Ball (`sRGB [117,117,117], roughness=1.0, metallic=0.0`)
/// and Mirror Chrome Ball (`sRGB [242,242,242], roughness=0.02, metallic=1.0`) blueprints.
pub fn build_lookdev_probe_blueprints(
    center: Vec3,
    right: Vec3,
    radius: f32,
) -> (EntityBlueprint, EntityBlueprint) {
    let r = radius.clamp(0.12, 1.5);
    let offset = right.normalize_or_zero() * (r * 1.35);
    let grey_pos = center - offset;
    let chrome_pos = center + offset;

    let mut grey_comps = BTreeMap::new();
    grey_comps.insert(
        "sdf".to_string(),
        json!({ "shape": { "Sphere": { "radius": r } }, "jitter": 0.0 }),
    );
    grey_comps.insert(
        "material".to_string(),
        json!({
            "color": [117, 117, 117],
            "roughness": 1.0,
            "metallic": 0.0,
            "color_noise": 0.0,
            "shading_model": "default_lit"
        }),
    );

    let mut chrome_comps = BTreeMap::new();
    chrome_comps.insert(
        "sdf".to_string(),
        json!({ "shape": { "Sphere": { "radius": r } }, "jitter": 0.0 }),
    );
    chrome_comps.insert(
        "material".to_string(),
        json!({
            "color": [242, 242, 242],
            "roughness": 0.02,
            "metallic": 1.0,
            "color_noise": 0.0,
            "shading_model": "default_lit"
        }),
    );

    let grey_bp = EntityBlueprint {
        name: LOOKDEV_GREY_NAME.to_string(),
        tags: vec![LOOKDEV_PROBE_TAG.to_string(), "lookdev_grey18".to_string()],
        transform: Transform {
            pos: grey_pos.to_array(),
            rot_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
        components: grey_comps,
        ..Default::default()
    };
    let chrome_bp = EntityBlueprint {
        name: LOOKDEV_CHROME_NAME.to_string(),
        tags: vec![LOOKDEV_PROBE_TAG.to_string(), "lookdev_chrome".to_string()],
        transform: Transform {
            pos: chrome_pos.to_array(),
            rot_deg: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        },
        components: chrome_comps,
        ..Default::default()
    };
    (grey_bp, chrome_bp)
}

/// Deterministic ECS-level Light Rig structural & game-performance audit.
pub fn audit_ecs_light_rig(world: &GameWorld) -> LightRigStructuralAudit {
    let mut audit = LightRigStructuralAudit::default();
    let mut positions: Vec<(String, Vec3)> = Vec::new();

    for &eid in world.entity_ids() {
        if is_lookdev_probe_in_world(world, eid) {
            audit.lookdev_probes_present += 1;
        }
        let Some(e) = world.hecs_entity(eid) else {
            continue;
        };
        let name = world
            .ecs
            .get::<&Name>(e)
            .ok()
            .map(|n| n.0.clone())
            .unwrap_or_else(|| format!("Entity_{}", eid.0));
        let pos = world
            .ecs
            .get::<&GlobalTransform>(e)
            .ok()
            .map(|g| g.0.w_axis.truncate())
            .unwrap_or(Vec3::ZERO);

        if let Ok(dl) = world.ecs.get::<&DirectionalLightComp>(e) {
            if dl.enabled {
                audit.enabled_lights += 1;
                audit.has_sky_or_directional = true;
                if dl.cast_shadows {
                    audit.shadow_casters += 1;
                }
                if !dl.intensity.is_finite() || dl.intensity < 0.0 || dl.intensity > 200.0 {
                    audit
                        .degenerate_lights
                        .push(format!("{name} (DirectionalLight invalid intensity={})", dl.intensity));
                }
                if dl.color == [1.0, 1.0, 1.0] {
                    audit.unmotivated_white_lights.push(name.clone());
                }
            }
        }
        if let Ok(sl) = world.ecs.get::<&SkyLightComp>(e) {
            if sl.enabled {
                audit.enabled_lights += 1;
                audit.has_sky_or_directional = true;
                if !sl.intensity.is_finite() || sl.intensity < 0.0 || sl.intensity > 50.0 {
                    audit
                        .degenerate_lights
                        .push(format!("{name} (SkyLight invalid intensity={})", sl.intensity));
                }
            }
        }
        if let Ok(pl) = world.ecs.get::<&PointLightComp>(e) {
            if pl.enabled {
                audit.enabled_lights += 1;
                if pl.cast_shadows {
                    audit.shadow_casters += 1;
                }
                if !pl.intensity.is_finite() || pl.intensity < 0.0 || !pl.radius.is_finite() || pl.radius <= 0.01 {
                    audit.degenerate_lights.push(format!(
                        "{name} (PointLight invalid intensity={} or radius={})",
                        pl.intensity, pl.radius
                    ));
                }
                if pl.color == [1.0, 1.0, 1.0] {
                    audit.unmotivated_white_lights.push(name.clone());
                }
                positions.push((name.clone(), pos));
            }
        }
        if let Ok(sp) = world.ecs.get::<&SpotLightComp>(e) {
            if sp.enabled {
                audit.enabled_lights += 1;
                if sp.cast_shadows {
                    audit.shadow_casters += 1;
                }
                if !sp.intensity.is_finite()
                    || sp.intensity < 0.0
                    || !sp.radius.is_finite()
                    || sp.radius <= 0.01
                    || sp.inner_cone_deg > sp.outer_cone_deg
                {
                    audit.degenerate_lights.push(format!(
                        "{name} (SpotLight invalid params: intensity={}, radius={}, cone={}..{})",
                        sp.intensity, sp.radius, sp.inner_cone_deg, sp.outer_cone_deg
                    ));
                }
                positions.push((name.clone(), pos));
            }
        }
        if let Ok(rl) = world.ecs.get::<&RectLightComp>(e) {
            if rl.enabled {
                audit.enabled_lights += 1;
                if rl.cast_shadows {
                    audit.shadow_casters += 1;
                }
                if !rl.intensity.is_finite()
                    || rl.intensity < 0.0
                    || rl.radius <= 0.01
                    || rl.width <= 0.01
                    || rl.height <= 0.01
                {
                    audit.degenerate_lights.push(format!(
                        "{name} (RectLight invalid dims/radius)"
                    ));
                }
                positions.push((name.clone(), pos));
            }
        }
    }

    // Detect coincident duplicate local lights (< 0.05m apart)
    for i in 0..positions.len() {
        for j in (i + 1)..positions.len() {
            if positions[i].1.distance(positions[j].1) < 0.05 {
                audit
                    .overlapping_lights
                    .push(format!("{} & {}", positions[i].0, positions[j].0));
            }
        }
    }
    audit
}

/// Project a world-space AABB `[min, max]` into pixel coordinates `[x0, y0, x1, y1]`.
pub fn project_world_aabb_to_screen_rect(
    camera: &OrbitCamera,
    width: u32,
    height: u32,
    min: Vec3,
    max: Vec3,
) -> Option<[u32; 4]> {
    let corners = [
        Vec3::new(min.x, min.y, min.z),
        Vec3::new(max.x, min.y, min.z),
        Vec3::new(min.x, max.y, min.z),
        Vec3::new(max.x, max.y, min.z),
        Vec3::new(min.x, min.y, max.z),
        Vec3::new(max.x, min.y, max.z),
        Vec3::new(min.x, max.y, max.z),
        Vec3::new(max.x, max.y, max.z),
    ];
    let mut u_min = f32::INFINITY;
    let mut v_min = f32::INFINITY;
    let mut u_max = f32::NEG_INFINITY;
    let mut v_max = f32::NEG_INFINITY;
    let mut valid = 0usize;
    for c in corners {
        if let Some((uv, _)) = camera.world_to_screen_uv(c, width, height) {
            u_min = u_min.min(uv.x);
            v_min = v_min.min(uv.y);
            u_max = u_max.max(uv.x);
            v_max = v_max.max(uv.y);
            valid += 1;
        }
    }
    if valid < 2 || u_max <= 0.0 || v_max <= 0.0 || u_min >= 1.0 || v_min >= 1.0 {
        return None;
    }
    let x0 = (u_min.clamp(0.0, 1.0) * width as f32) as u32;
    let y0 = (v_min.clamp(0.0, 1.0) * height as f32) as u32;
    let x1 = (u_max.clamp(0.0, 1.0) * width as f32).ceil() as u32;
    let y1 = (v_max.clamp(0.0, 1.0) * height as f32).ceil() as u32;
    if x1 <= x0 + 2 || y1 <= y0 + 2 {
        return None;
    }
    Some([x0, y0, x1.min(width), y1.min(height)])
}

/// Dailies Review Package file paths generated on a `VerificationGate`.
#[derive(Clone, Debug)]
pub struct DailiesArtifacts {
    pub aov_sheet_path: PathBuf,
    pub clay_pass_path: PathBuf,
    pub final_path: PathBuf,
    pub before_after_diff_path: Option<PathBuf>,
}

impl EngineHost {
    /// Spawn (or replace) the calibrated Lookdev 18% Matte Grey Ball + Mirror Chrome Ball rig
    /// inside one undoable CommandBus transaction.
    pub fn spawn_lookdev_calibration_rig(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_entity: Option<&str>,
        radius: f32,
    ) -> Result<Value, String> {
        let _ = self.remove_lookdev_calibration_rig(device, queue)?;
        let cam = self.effective_camera();
        let (forward, right, _) = cam.basis();

        let center = if let Some(tok) = target_entity {
            let found_id = tok
                .trim()
                .parse::<u64>()
                .ok()
                .map(EntityId)
                .filter(|id| self.state.world.hecs_entity(*id).is_some())
                .or_else(|| {
                    self.state.world.entity_ids().iter().copied().find(|&id| {
                        self.state
                            .world
                            .hecs_entity(id)
                            .and_then(|e| {
                                self.state
                                    .world
                                    .ecs
                                    .get::<&Name>(e)
                                    .ok()
                                    .map(|n| n.0.eq_ignore_ascii_case(tok))
                            })
                            .unwrap_or(false)
                    })
                });
            if let Some(eid) = found_id {
                let (mn, mx, _) = compute_entity_world_aabb(
                    &self.state.world,
                    &mut self.state.assets,
                    eid,
                    16.0,
                )
                .unwrap_or((Vec3::ZERO, Vec3::splat(1.0), 0));
                let c = (mn + mx) * 0.5;
                let half_x = (mx.x - mn.x).abs() * 0.5 + radius * 2.4;
                c + right * half_x
            } else {
                cam.eye_position() + forward * (cam.distance * 0.52).clamp(2.2, 6.0)
            }
        } else {
            cam.eye_position() + forward * (cam.distance * 0.52).clamp(2.2, 6.0)
        };

        let (grey_bp, chrome_bp) = build_lookdev_probe_blueprints(center, right, radius);
        let policy = self.active_execution_policy(false, false);
        let rec1 = self.execute_command_with_policy(
            device,
            queue,
            CommandSource::Agent,
            EngineCommand::SpawnEntity { blueprint: grey_bp },
            None,
            &policy,
        )?;
        let rec2 = self.execute_command_with_policy(
            device,
            queue,
            CommandSource::Agent,
            EngineCommand::SpawnEntity {
                blueprint: chrome_bp,
            },
            None,
            &policy,
        )?;
        Ok(json!({
            "ok": true,
            "action": "spawn",
            "grey_entity_id": rec1.affected_entity.map(|e| e.0),
            "chrome_entity_id": rec2.affected_entity.map(|e| e.0),
            "center": center.to_array(),
            "radius": radius,
        }))
    }

    /// Remove all temporary Lookdev calibration spheres (`splax_lookdev_probe`) cleanly.
    pub fn remove_lookdev_calibration_rig(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Value, String> {
        let probe_ids: Vec<EntityId> = self
            .state
            .world
            .entity_ids()
            .iter()
            .copied()
            .filter(|&id| is_lookdev_probe_in_world(&self.state.world, id))
            .collect();
        let policy = self.active_execution_policy(false, false);
        let mut removed = Vec::new();
        for id in probe_ids {
            let _ = self.execute_command_with_policy(
                device,
                queue,
                CommandSource::Agent,
                EngineCommand::DeleteEntity { id },
                None,
                &policy,
            )?;
            removed.push(id.0);
        }
        Ok(json!({
            "ok": true,
            "action": "remove",
            "removed_count": removed.len(),
            "removed_ids": removed,
        }))
    }

    /// Run complete deterministic Film + Game Lighting QC on the live EngineHost.
    pub fn run_lighting_qc(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cfg: &LightingQcConfig,
    ) -> Result<LightingQcReport, String> {
        self.flush_pending_gpu_state(device, queue);
        let rig_audit = audit_ecs_light_rig(&self.state.world);

        let eff_cam = self.effective_camera();
        let eff_settings = self.effective_render_settings();
        self.sync_scene_lighting(&eff_settings);

        let mut s_final = eff_settings.clone();
        s_final.debug_view = DebugView::Final;
        let (w, h, final_rgba) = self.renderer.render_frame_to_rgba8(
            device,
            queue,
            &self.pool,
            &self.pool_splats_cpu,
            &eff_cam,
            &s_final,
            self.elapsed_anim,
            1,
        );
        let (_nw, _nh, nan_rgba) = self.renderer.render_retained_debug_rgba8(
            device,
            queue,
            &eff_settings,
            DebugView::NanInfDetector,
            1,
        );
        let (_lw, _lh, lc_rgba) = self.renderer.render_retained_debug_rgba8(
            device,
            queue,
            &eff_settings,
            DebugView::LightComplexity,
            1,
        );

        // Locate Lookdev Grey & Chrome spheres in screen space if present
        let mut grey_rect = None;
        let mut chrome_rect = None;
        let mut hero_rects = Vec::new();
        let mut fallback_hero: Option<(f32, ProjectedEntityRect)> = None;

        let eids: Vec<EntityId> = self.state.world.entity_ids().to_vec();
        for eid in eids {
            let Some(e) = self.state.world.hecs_entity(eid) else {
                continue;
            };
            let name = self
                .state
                .world
                .ecs
                .get::<&Name>(e)
                .ok()
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("Entity_{}", eid.0));
            let Some((mn, mx, _)) =
                compute_entity_world_aabb(&self.state.world, &mut self.state.assets, eid, 16.0)
            else {
                continue;
            };
            let Some(rect) = project_world_aabb_to_screen_rect(&eff_cam, w, h, mn, mx) else {
                continue;
            };

            if name == LOOKDEV_GREY_NAME {
                grey_rect = Some(rect);
                continue;
            }
            if name == LOOKDEV_CHROME_NAME {
                chrome_rect = Some(rect);
                continue;
            }
            if is_lighting_entity_in_world(&self.state.world, eid) {
                continue;
            }

            if !cfg.hero_entities.is_empty() {
                if cfg
                    .hero_entities
                    .iter()
                    .any(|hname| hname.eq_ignore_ascii_case(&name) || hname == &eid.0.to_string())
                {
                    hero_rects.push(ProjectedEntityRect {
                        entity_id: eid.0,
                        entity_name: name,
                        rect_px: rect,
                    });
                }
            } else {
                let area = ((rect[2] - rect[0]) as f32) * ((rect[3] - rect[1]) as f32);
                let frame_area = (w * h).max(1) as f32;
                // Exclude full-frame ground/backdrop slabs (>65% screen area)
                if area < frame_area * 0.65 && area > 64.0 {
                    if fallback_hero
                        .as_ref()
                        .map(|(best_a, _)| area > *best_a)
                        .unwrap_or(true)
                    {
                        fallback_hero = Some((
                            area,
                            ProjectedEntityRect {
                                entity_id: eid.0,
                                entity_name: name,
                                rect_px: rect,
                            },
                        ));
                    }
                }
            }
        }
        if hero_rects.is_empty() {
            if let Some((_, hr)) = fallback_hero {
                hero_rects.push(hr);
            }
        }

        Ok(evaluate_lighting_qc(
            w,
            h,
            &final_rgba,
            Some(&nan_rgba),
            Some(&lc_rgba),
            rig_audit,
            grey_rect,
            chrome_rect,
            &hero_rects,
            cfg,
        ))
    }

    /// Generate the complete Dailies visual review package onto disk:
    /// 1. 3x3 `Lighting` AOV sheet (incl. `FalseColorExposure` + `LightComplexity`)
    /// 2. `LightingOnly` (Clay) pure-lighting pass
    /// 3. `Final` frame + optional `Before | After | Diff` triptych
    pub fn capture_dailies_package(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        artifacts_dir: &Path,
        seq: u64,
        before_path: Option<&Path>,
    ) -> Result<DailiesArtifacts, String> {
        let dailies_dir = artifacts_dir.join("dailies");
        let _ = std::fs::create_dir_all(&dailies_dir);
        self.flush_pending_gpu_state(device, queue);

        let eff_cam = self.effective_camera();
        let eff_settings = self.effective_render_settings();
        self.sync_scene_lighting(&eff_settings);

        let aov_sheet_path = dailies_dir.join(format!("lighting_aov_sheet_{seq:04}.png"));
        render_debug_contact_sheet(
            device,
            queue,
            &mut self.renderer,
            &self.pool,
            &self.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            DebugSheetPreset::Lighting,
            320,
            180,
            self.elapsed_anim,
            &aov_sheet_path,
        )?;

        let final_path = dailies_dir.join(format!("final_{seq:04}.png"));
        let mut s_final = eff_settings.clone();
        s_final.debug_view = DebugView::Final;
        let (fw, fh, final_rgba) = self.renderer.render_frame_to_rgba8(
            device,
            queue,
            &self.pool,
            &self.pool_splats_cpu,
            &eff_cam,
            &s_final,
            self.elapsed_anim,
            1,
        );
        save_rgba8_png(&final_path, fw, fh, &final_rgba)?;

        let clay_pass_path = dailies_dir.join(format!("clay_lighting_only_{seq:04}.png"));
        let (cw, ch, clay_rgba) = self.renderer.render_retained_debug_rgba8(
            device,
            queue,
            &eff_settings,
            DebugView::LightingOnly,
            1,
        );
        save_rgba8_png(&clay_pass_path, cw, ch, &clay_rgba)?;

        let before_after_diff_path = if let Some(bp) = before_path.filter(|p| p.exists()) {
            let diff_p = dailies_dir.join(format!("before_after_diff_{seq:04}.png"));
            compose_before_after_diff_triptych(bp, &final_path, &diff_p)
                .ok()
                .map(|_| diff_p)
        } else {
            None
        };

        Ok(DailiesArtifacts {
            aov_sheet_path,
            clay_pass_path,
            final_path,
            before_after_diff_path,
        })
    }
}
