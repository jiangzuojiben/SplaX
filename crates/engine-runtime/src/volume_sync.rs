//! ECS `VolumeComp` -> `engine_render::volume::SceneVolumeInput` collector.
//! Resolves Procedural, SparseAsset (`.cvol` via `AssetServer`), FluidSim, and MpmInject volumes
//! with deterministic content hashing so unchanged frames incur zero GPU buffer re-uploads.

use engine_assets::asset_server::AssetServer;
use engine_ecs::components::{ForceFieldComp, ForceFieldKind, GlobalTransform};
use engine_ecs::world::GameWorld;
use engine_volume::{VolumeComp, VolumeSourceKind};
use engine_wind::{WindFieldComp, WindMotorComp, WindMotorKind};
use engine_render::volume::{
    SceneVolumeInput, SceneVolumeItem, VOL_SOURCE_DYNAMIC_SIM, VOL_SOURCE_PROCEDURAL,
    VOL_SOURCE_SPARSE_BRICK,
};
use engine_render::volume_sim::SceneVolumeForce;
use glam::{Mat4, Vec3};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub fn collect_scene_volumes(
    world: &GameWorld,
    assets: &mut AssetServer,
    elapsed_time: f32,
    use_mip1: bool,
) -> SceneVolumeInput {
    let mut volumes = Vec::new();
    let mut hasher = DefaultHasher::new();
    let mut next_sim_slot = 0u32;

    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(vc) = world.ecs.get::<&VolumeComp>(e) else {
            continue;
        };
        if !vc.enabled {
            continue;
        }
        let model = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);

        let source_kind: u32;
        let mut shape_or_sim_slot = 0u32;
        let mut fbm_octaves = 3u32;
        let mut fbm_scale = 3.5f32;
        let mut scroll_vel = [0.0f32; 3];
        let mut edge_softness = 0.22f32;
        let mut sparse_frame = None;
        let mut voxel_size_local = 1.0 / 32.0;

        let mut sim_buoyancy = 2.4f32;
        let mut sim_vorticity = 1.8f32;
        let mut sim_dissipation = 0.96f32;
        let mut sim_fuel_rate = 0.0f32;
        let mut sim_emitter_radius = 0.22f32;
        let mut is_mpm_inject = false;
        let mut mpm_splat_radius = 0.28f32;
        let mut mpm_inject_density = 1.0f32;
        let mut frame_key = 0usize;

        match &vc.source {
            VolumeSourceKind::Procedural {
                shape,
                fbm_octaves: oct,
                fbm_scale: sc,
                scroll_vel: vel,
                edge_softness: soft,
            } => {
                source_kind = VOL_SOURCE_PROCEDURAL;
                shape_or_sim_slot = *shape as u32;
                fbm_octaves = *oct;
                fbm_scale = *sc;
                scroll_vel = *vel;
                edge_softness = *soft;
                voxel_size_local = 1.0 / 28.0;
            }
            VolumeSourceKind::SparseAsset {
                uri,
                preset,
                bake_res,
                frame_rate,
                looping,
                playback_time,
            } => {
                source_kind = VOL_SOURCE_SPARSE_BRICK;
                let asset = if !uri.trim().is_empty() {
                    assets
                        .ensure_volume_uri_loaded(uri.trim())
                        .unwrap_or_else(|_| assets.get_or_bake_volume_preset(*preset, *bake_res))
                } else {
                    assets.get_or_bake_volume_preset(*preset, *bake_res)
                };
                let mip_idx = if use_mip1 && asset.mips.len() > 1 { 1 } else { 0 };
                let fps = if *frame_rate > 0.0 {
                    *frame_rate
                } else {
                    asset.frame_rate.max(1.0)
                };
                let total_f = asset.frame_count().max(1);
                let t = (*playback_time + elapsed_time).max(0.0);
                let raw_f = (t * fps).floor() as usize;
                let fi = if *looping {
                    raw_f % total_f
                } else {
                    raw_f.min(total_f - 1)
                };
                frame_key = (mip_idx << 16) | fi;
                if let Some(mip) = asset.mip(mip_idx) {
                    voxel_size_local = mip.voxel_size.max(1.0 / 128.0);
                    if let Some(f) = mip.frames.get(fi) {
                        sparse_frame = Some(Arc::new(f.clone()));
                    }
                }
            }
            VolumeSourceKind::FluidSim {
                grid_res: _,
                buoyancy,
                vorticity,
                dissipation,
                fuel_rate,
                emitter_radius,
            } => {
                source_kind = VOL_SOURCE_DYNAMIC_SIM;
                shape_or_sim_slot = next_sim_slot.min(3);
                next_sim_slot = (next_sim_slot + 1).min(4);
                sim_buoyancy = *buoyancy;
                sim_vorticity = *vorticity;
                sim_dissipation = *dissipation;
                sim_fuel_rate = *fuel_rate;
                sim_emitter_radius = *emitter_radius;
                voxel_size_local = 1.0 / 32.0;
            }
            VolumeSourceKind::MpmInject {
                source_tag: _,
                splat_radius,
                inject_density,
            } => {
                source_kind = VOL_SOURCE_DYNAMIC_SIM;
                shape_or_sim_slot = next_sim_slot.min(3);
                next_sim_slot = (next_sim_slot + 1).min(4);
                is_mpm_inject = true;
                mpm_splat_radius = *splat_radius;
                mpm_inject_density = *inject_density;
                voxel_size_local = 1.0 / 32.0;
            }
        }

        id.0.hash(&mut hasher);
        source_kind.hash(&mut hasher);
        shape_or_sim_slot.hash(&mut hasher);
        frame_key.hash(&mut hasher);
        for c in model.to_cols_array() {
            c.to_bits().hash(&mut hasher);
        }
        for c in vc.albedo {
            c.to_bits().hash(&mut hasher);
        }
        vc.density_scale.to_bits().hash(&mut hasher);
        vc.absorption_scale.to_bits().hash(&mut hasher);
        for c in vc.emissive_color {
            c.to_bits().hash(&mut hasher);
        }
        vc.emissive_intensity.to_bits().hash(&mut hasher);
        vc.blackbody_temp_k.to_bits().hash(&mut hasher);
        vc.blackbody_intensity.to_bits().hash(&mut hasher);
        vc.phase_g_forward.to_bits().hash(&mut hasher);
        vc.phase_g_back.to_bits().hash(&mut hasher);
        vc.phase_lobe_blend.to_bits().hash(&mut hasher);
        vc.multi_scatter_strength.to_bits().hash(&mut hasher);
        vc.cast_volumetric_shadow.hash(&mut hasher);
        vc.receive_shadows.hash(&mut hasher);
        (vc.stylize_mode as u32).hash(&mut hasher);
        vc.band_palette.len().hash(&mut hasher);
        for stop in &vc.band_palette {
            for f in stop {
                f.to_bits().hash(&mut hasher);
            }
        }
        for sp in vc.band_flow_speeds {
            sp.to_bits().hash(&mut hasher);
        }
        vc.band_softness.to_bits().hash(&mut hasher);

        volumes.push(SceneVolumeItem {
            entity_id: id.0,
            model,
            source_kind,
            shape_or_sim_slot,
            fbm_octaves,
            fbm_scale,
            scroll_vel,
            edge_softness,
            albedo: vc.albedo,
            density_scale: vc.density_scale,
            absorption_scale: vc.absorption_scale,
            emissive_color: vc.emissive_color,
            emissive_intensity: vc.emissive_intensity,
            blackbody_temp_k: vc.blackbody_temp_k,
            blackbody_intensity: vc.blackbody_intensity,
            phase_g_forward: vc.phase_g_forward,
            phase_g_back: vc.phase_g_back,
            phase_lobe_blend: vc.phase_lobe_blend,
            multi_scatter_strength: vc.multi_scatter_strength,
            cast_volumetric_shadow: vc.cast_volumetric_shadow,
            receive_shadows: vc.receive_shadows,
            stylize_mode: vc.stylize_mode,
            sparse_frame,
            voxel_size_local,
            sim_buoyancy,
            sim_vorticity,
            sim_dissipation,
            sim_fuel_rate,
            sim_emitter_radius,
            is_mpm_inject,
            mpm_splat_radius,
            mpm_inject_density,
            band_palette: vc.band_palette.clone(),
            band_flow_speeds: vc.band_flow_speeds,
            band_softness: vc.band_softness,
        });
    }

    // Collect active ForceFieldComp entities to couple Wind / Vortex / Radial forces into GPU FluidSim!
    let mut forces = Vec::new();
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(ff) = world.ecs.get::<&ForceFieldComp>(e) else {
            continue;
        };
        if !ff.enabled || ff.strength.abs() <= 1e-4 {
            continue;
        }
        let model = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let pos = model.transform_point3(Vec3::ZERO);
        let kind = match ff.kind {
            ForceFieldKind::Wind => 0u32,
            ForceFieldKind::RadialExplosion => 1u32,
            ForceFieldKind::Vortex => 2u32,
            ForceFieldKind::GravityZone => 0u32,
        };
        let dir = if matches!(ff.kind, ForceFieldKind::GravityZone) {
            Vec3::new(0.0, -1.0, 0.0)
        } else {
            let d = Vec3::from_array(ff.direction);
            if d.length_squared() > 1e-4 {
                d.normalize()
            } else {
                Vec3::X
            }
        };
        forces.push(SceneVolumeForce {
            position: pos.to_array(),
            radius: ff.radius.max(0.5),
            direction: dir.to_array(),
            strength: ff.strength,
            kind,
        });
    }

    // Also couple unified WindFieldComp global breeze & WindMotorComp forces into GPU FluidSim plumes!
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Ok(wf) = world.ecs.get::<&WindFieldComp>(e) {
            if wf.enabled && wf.global_speed > 0.05 {
                let d = Vec3::from(wf.global_direction).normalize_or_zero();
                let dir = if d.length_squared() > 1e-4 { d } else { Vec3::X };
                forces.push(SceneVolumeForce {
                    position: [0.0, 0.0, 0.0],
                    radius: 100.0, // >= 50 triggers uniform global wind in volume_fluid_sim.wgsl
                    direction: dir.to_array(),
                    strength: wf.global_speed * 0.65,
                    kind: 0,
                });
            }
        }
        if let Ok(wm) = world.ecs.get::<&WindMotorComp>(e) {
            if wm.enabled && wm.strength.abs() > 1e-4 {
                let model = world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0)
                    .unwrap_or(Mat4::IDENTITY);
                let pos = model.w_axis.truncate();
                let wdir = model.transform_vector3(Vec3::from(wm.direction));
                let dir = if wdir.length_squared() > 1e-4 {
                    wdir.normalize()
                } else {
                    Vec3::Y
                };
                let kind = match wm.kind {
                    WindMotorKind::Directional
                    | WindMotorKind::ThermalUpdraft
                    | WindMotorKind::SplineFlow
                    | WindMotorKind::Wake => 0u32,
                    WindMotorKind::Omni => 1u32,
                    WindMotorKind::Vortex => 2u32,
                };
                forces.push(SceneVolumeForce {
                    position: pos.to_array(),
                    radius: wm.shape.bounding_radius().max(0.5),
                    direction: dir.to_array(),
                    strength: wm.strength * 0.75,
                    kind,
                });
            }
        }
    }

    SceneVolumeInput {
        volumes,
        forces,
        signature: hasher.finish(),
    }
}
