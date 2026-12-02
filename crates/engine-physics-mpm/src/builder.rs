use bytemuck::{Pod, Zeroable};
use engine_assets::asset_server::AssetServer;
use engine_ecs::components::*;
use engine_ecs::world::GameWorld;
pub use engine_scene::scene_doc::preset_mpm_playground;
use engine_scene::scene_doc::{
    ChemistrySurfaceBinding, SkinnedSplatBinding, TerrainTrailBinding,
    apply_entity_paint_layer_in_place, apply_pixel_material_to_external_splat, collect_world_solids,
    emit_entity_materials, resolve_entity_destruct_bricks, resolve_entity_local_asset,
    resolve_entity_terrain_chunks,
};
use engine_splat::sdf::{
    CsgOp, SdfModifier, SdfShape, bounds_with_modifiers, eval_shape_with_modifiers,
};
use engine_splat::types::{
    AnimMode, GpuInstance, MaterialGpu, SplatGpu, WorldBuffer, compute_bounds,
    covariance_from_basis, tangent_basis, unpack_normal_anim,
};
use glam::{Mat4, Vec3};
use std::collections::{HashMap, HashSet};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

pub const MAX_FORCE_FIELDS: usize = 8;
pub const MAX_COLLIDERS: usize = 16;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ForceFieldGpu {
    pub pos_radius: [f32; 4],
    pub dir_strength: [f32; 4],
    pub kind_enabled: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SdfColliderGpu {
    pub pos_shape: [f32; 4],
    pub ext_friction: [f32; 4],
    pub vel_pad: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct RigidBodyGpu {
    pub com_mass: [f32; 4],
    pub vel_is_kinematic: [f32; 4],
    pub quat: [f32; 4],
    pub osc_amp_freq: [f32; 4],
    pub rest_com_pad: [f32; 4],
    pub kin_vel_pad: [f32; 4],
    pub range: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ClothSheetGpu {
    pub particle_start: u32,
    pub cols: u32,
    pub rows: u32,
    pub pin_mode: u32,
    pub params: [f32; 4],
}

/// World-space 2D height+normal and river flow maps extracted from the active `TerrainComp`
/// for zero-storage-buffer GPU MPM collision & flow drag (`texture_2d<f32>`).
#[derive(Clone, Debug)]
pub struct MpmTerrainField {
    pub grid_x: u32,
    pub grid_z: u32,
    pub min_x: f32,
    pub min_z: f32,
    pub size_x: f32,
    pub size_z: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub friction: f32,
    pub water_level: Option<f32>,
    pub flow_strength: f32,
    pub height_normal_rgba: Vec<[f32; 4]>,
    pub flow_rgba: Vec<[f32; 4]>,
}

/// Extract world-space `MpmTerrainField` textures from a `TerrainComp` and its `GlobalTransform`.
/// Supports arbitrary translation, scale, AND rotation (resampling over the rotated world XZ AABB
/// whenever `rot` is non-identity or XZ axes are reflected).
pub fn extract_mpm_terrain_field(tc: &TerrainComp, global: Mat4) -> MpmTerrainField {
    let grid = tc.materialize_grid();
    let (scale, rot, pos) = if global.is_finite() && global.determinant().abs() > 1e-6 {
        global.to_scale_rotation_translation()
    } else {
        (Vec3::ONE, glam::Quat::IDENTITY, Vec3::ZERO)
    };
    let is_rotated_or_flipped =
        rot.angle_between(glam::Quat::IDENTITY) > 1e-4 || scale.x < 0.0 || scale.z < 0.0;

    if is_rotated_or_flipped {
        let ox = grid.origin_x();
        let oz = grid.origin_z();
        let wx_span = grid.world_size_x();
        let wz_span = grid.world_size_z();
        let corners = [
            global.transform_point3(Vec3::new(ox, 0.0, oz)),
            global.transform_point3(Vec3::new(ox + wx_span, 0.0, oz)),
            global.transform_point3(Vec3::new(ox, 0.0, oz + wz_span)),
            global.transform_point3(Vec3::new(ox + wx_span, 0.0, oz + wz_span)),
        ];
        let mut min_x = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        let mut max_z = f32::NEG_INFINITY;
        for c in corners {
            min_x = min_x.min(c.x);
            max_x = max_x.max(c.x);
            min_z = min_z.min(c.z);
            max_z = max_z.max(c.z);
        }
        let size_x = (max_x - min_x).max(1e-3);
        let size_z = (max_z - min_z).max(1e-3);
        let gx = grid.grid_x.max(2);
        let gz = grid.grid_z.max(2);
        let mut height_normal_rgba = Vec::with_capacity((gx * gz) as usize);
        let mut flow_rgba = Vec::with_capacity((gx * gz) as usize);
        let mut min_y = f32::INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for iz in 0..gz {
            let wz = min_z + (iz as f32 / (gz - 1) as f32) * size_z;
            for ix in 0..gx {
                let wx = min_x + (ix as f32 / (gx - 1) as f32) * size_x;
                let s = tc.sample_world(global, wx, wz);
                let h = if s.height.is_finite() { s.height } else { pos.y };
                min_y = min_y.min(h);
                max_y = max_y.max(h);
                let n = Vec3::from(s.normal).normalize_or_zero();
                let n = if n.is_finite() && n.length_squared() > 0.25 {
                    n
                } else {
                    Vec3::Y
                };
                height_normal_rgba.push([h, n.x, n.y, n.z]);
                flow_rgba.push([s.flow[0], s.flow[1], 0.0, 0.0]);
            }
        }
        if !min_y.is_finite() || !max_y.is_finite() {
            min_y = pos.y;
            max_y = pos.y + 1.0;
        }
        let sy = if scale.y.is_finite() && scale.y.abs() > 1e-3 {
            scale.y
        } else {
            1.0
        };
        let py = if pos.y.is_finite() { pos.y } else { 0.0 };
        let water_level = grid.water_level.filter(|w| w.is_finite()).map(|w| w * sy + py);
        if let Some(wl) = water_level {
            min_y = min_y.min(wl);
            max_y = max_y.max(wl);
        }
        return MpmTerrainField {
            grid_x: gx,
            grid_z: gz,
            min_x,
            min_z,
            size_x,
            size_z,
            min_y,
            max_y,
            friction: 0.35,
            water_level,
            flow_strength: 3.0,
            height_normal_rgba,
            flow_rgba,
        };
    }

    let sx = if scale.x.is_finite() && scale.x.abs() > 1e-3 {
        scale.x.abs()
    } else {
        1.0
    };
    let sy = if scale.y.is_finite() && scale.y.abs() > 1e-3 {
        scale.y
    } else {
        1.0
    };
    let sz = if scale.z.is_finite() && scale.z.abs() > 1e-3 {
        scale.z.abs()
    } else {
        1.0
    };
    let px = if pos.x.is_finite() { pos.x } else { 0.0 };
    let py = if pos.y.is_finite() { pos.y } else { 0.0 };
    let pz = if pos.z.is_finite() { pos.z } else { 0.0 };

    let mut height_normal_rgba = grid.build_height_normal_pixels(py, sy);
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for hn in &mut height_normal_rgba {
        if hn[0].is_finite() {
            min_y = min_y.min(hn[0]);
            max_y = max_y.max(hn[0]);
        }
        if (sx - 1.0).abs() > 1e-4 || (sz - 1.0).abs() > 1e-4 {
            let n = Vec3::new(hn[1] / sx, hn[2], hn[3] / sz).normalize_or_zero();
            let n = if n.is_finite() && n.length_squared() > 0.25 {
                n
            } else {
                Vec3::Y
            };
            hn[1] = n.x;
            hn[2] = n.y;
            hn[3] = n.z;
        }
    }
    if !min_y.is_finite() || !max_y.is_finite() {
        min_y = py;
        max_y = py + 1.0;
    }

    let mut flow_rgba = Vec::with_capacity((grid.grid_x * grid.grid_z) as usize);
    for f in &grid.flow {
        let fx = if f[0].is_finite() { f[0] * sx } else { 0.0 };
        let fz = if f[1].is_finite() { f[1] * sz } else { 0.0 };
        flow_rgba.push([fx, fz, 0.0, 0.0]);
    }

    let water_level = grid.water_level.filter(|w| w.is_finite()).map(|w| w * sy + py);
    if let Some(wl) = water_level {
        min_y = min_y.min(wl);
        max_y = max_y.max(wl);
    }

    MpmTerrainField {
        grid_x: grid.grid_x,
        grid_z: grid.grid_z,
        min_x: grid.origin_x() * sx + px,
        min_z: grid.origin_z() * sz + pz,
        size_x: (grid.world_size_x() * sx).max(1e-3),
        size_z: (grid.world_size_z() * sz).max(1e-3),
        min_y,
        max_y,
        friction: 0.35,
        water_level,
        flow_strength: 3.0,
        height_normal_rgba,
        flow_rgba,
    }
}

/// CPU-prepared rest-state SoA buffers ready for upload to `MpmSolver` + unified `WorldBuffer`.
pub struct MpmBuildOutput {
    pub world_buffer: WorldBuffer,
    /// Per-splat GPU instance indices (`WORLD_SPACE_LIVE | ACTIVE`, carrying exact `EntityId` for picking).
    pub splat_instance_ids: Vec<u32>,
    pub instances: Vec<GpuInstance>,
    /// Mapping from `EntityId` to its GPU instance slot (covers BOTH static and MPM entities).
    pub entity_to_instance: HashMap<EntityId, u32>,
    /// Entities whose splats are simulated by GPU MPM (`WORLD_SPACE_LIVE` permanently).
    pub mpm_entity_ids: HashSet<EntityId>,
    /// Rest-pose `GlobalTransform` matrices for static non-MPM entities (enables delta-transform GPU moves in Play).
    pub static_rest_models: HashMap<EntityId, Mat4>,
    /// Static entities with `SkeletonComp { skinned: true }` kept in local space for `GpuSplatSkinner`.
    pub skinned_entity_ids: HashSet<EntityId>,
    pub skinned_bindings: Vec<SkinnedSplatBinding>,
    pub terrain_trail_bindings: Vec<TerrainTrailBinding>,
    pub chemistry_surface_bindings: Vec<ChemistrySurfaceBinding>,
    pub terrain_field: Option<MpmTerrainField>,
    /// Start index of tail-packed `TerrainComp` splats (all MPM particles strictly precede this offset,
    /// enabling runtime Play-mode terrain craters without shifting any MPM particle `splat_idx`!).
    pub terrain_tail_splat_offset: u32,
    pub materials: Vec<MaterialGpu>,
    pub pos_mass: Vec<[f32; 4]>,
    pub vel_jp: Vec<[f32; 4]>,
    pub deform_f: Vec<[f32; 4]>,
    pub affine_c: Vec<[f32; 4]>,
    pub rest_cov: Vec<[f32; 4]>,
    pub rot_norm: Vec<[f32; 4]>,
    pub rigid_rest_offset: Vec<[f32; 4]>,
    pub rigid_bodies: Vec<RigidBodyGpu>,
    pub cloth_sheets: Vec<ClothSheetGpu>,
    pub force_fields: Vec<ForceFieldGpu>,
    pub colliders: Vec<SdfColliderGpu>,
    pub domain_min: [f32; 3],
    pub domain_size: f32,
    pub floor_y: f32,
}

impl MpmBuildOutput {
    pub fn particle_count(&self) -> u32 {
        self.pos_mass.len() as u32
    }
}

/// Convenience wrapper when no external `AssetServer` is required.
pub fn build_mpm_world(world: &GameWorld, res_override: Option<f32>) -> MpmBuildOutput {
    build_mpm_world_with_assets(world, None, res_override)
}

/// Assemble a `GameWorld` into BOTH a unified 64B `WorldBuffer` (static + MPM visible + hidden interior
/// volumetric particles) AND SoA rest-state MPM physics arrays, reusing `AssetServer`'s local-space cache
/// (eliminating double-baking across Edit/Play, Transform moves, and repeated MPM rebuilds!).
pub fn build_mpm_world_with_assets(
    world: &GameWorld,
    assets: Option<&mut AssetServer>,
    res_override: Option<f32>,
) -> MpmBuildOutput {
    let mut fallback_assets = AssetServer::new();
    let asset_server: &mut AssetServer = match assets {
        Some(a) => a,
        None => &mut fallback_assets,
    };

    let res = res_override.unwrap_or(world.meta.default_res).clamp(0.05, 0.35);
    let mut colliders = Vec::new();
    let mut force_fields = Vec::new();

    // Collect animated entity names bound to SkeletonComp bones so they are NOT frozen as static colliders
    let mut animated_bound_names: HashSet<String> = HashSet::new();
    for &id in world.entity_ids() {
        if let Some(e) = world.hecs_entity(id) {
            if let Ok(sk) = world.ecs.get::<&SkeletonComp>(e) {
                for b in &sk.rig.bones {
                    if let Some(ref bn) = b.bound_entity_name {
                        animated_bound_names.insert(bn.to_ascii_lowercase());
                    }
                }
            }
        }
    }

    // 1. Collect conservative static SDF colliders (for all active non-MPM, non-animated solids)
    for (id, name, solid) in collect_world_solids(world) {
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if world.ecs.get::<&MpmBodyComp>(e).is_ok()
            || world.ecs.get::<&SkeletonComp>(e).is_ok()
            || world.ecs.get::<&BoneSocketComp>(e).is_ok()
            || animated_bound_names.contains(&name.to_ascii_lowercase())
        {
            continue;
        }
        if !matches!(solid.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. })
            && colliders.len() < MAX_COLLIDERS
        {
            let ext =
                bounds_with_modifiers(&solid.shape, &solid.modifiers) * Vec3::from(solid.scale).abs();
            let (shape_id, ext_vec) = match solid.shape {
                SdfShape::Sphere { radius } if solid.modifiers.is_empty() => {
                    (1.0f32, [radius * solid.scale[0].abs(), 0.0, 0.0])
                }
                _ => (2.0f32, ext.to_array()),
            };
            colliders.push(SdfColliderGpu {
                pos_shape: [solid.pos[0], solid.pos[1], solid.pos[2], shape_id],
                ext_friction: [ext_vec[0], ext_vec[1], ext_vec[2], 0.45],
                vel_pad: [0.0; 4],
            });
        }
    }

    // 2. Collect ForceFields & assemble ALL static non-MPM entities via AssetServer cache (ZERO double-bake!)
    let mut splats: Vec<SplatGpu> = Vec::with_capacity(8192);
    let mut instances: Vec<GpuInstance> = Vec::new();
    let mut splat_instance_ids: Vec<u32> = Vec::with_capacity(8192);
    let mut entity_to_instance: HashMap<EntityId, u32> = HashMap::new();
    let mut mpm_entity_ids: HashSet<EntityId> = HashSet::new();
    let mut static_rest_models: HashMap<EntityId, Mat4> = HashMap::new();
    let mut skinned_entity_ids: HashSet<EntityId> = HashSet::new();
    let mut skinned_bindings: Vec<SkinnedSplatBinding> = Vec::new();
    let mut terrain_trail_bindings: Vec<TerrainTrailBinding> = Vec::new();
    let mut chemistry_surface_bindings: Vec<ChemistrySurfaceBinding> = Vec::new();
    let mut terrain_field: Option<MpmTerrainField> = None;

    let mut mpm_sdf_entities: Vec<(EntityId, ProceduralSdfComp, MpmBodyComp)> = Vec::new();
    let mut mpm_emitter_entities: Vec<(EntityId, ParticleVolumeComp, MpmBodyComp)> = Vec::new();
    let mut mpm_external_entities: Vec<(EntityId, MpmBodyComp)> = Vec::new();
    let mut mpm_voxel_entities: Vec<(EntityId, MpmBodyComp)> = Vec::new();
    let mut terrain_entities: Vec<EntityId> = Vec::new();
    let mut static_voxel_entities: Vec<EntityId> = Vec::new();

    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Ok(ff) = world.ecs.get::<&ForceFieldComp>(e) {
            if force_fields.len() < MAX_FORCE_FIELDS {
                let pos = world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|g| g.0.transform_point3(Vec3::ZERO))
                    .unwrap_or(Vec3::ZERO);
                let dir = Vec3::from(ff.direction).normalize_or_zero();
                let kind_u = match ff.kind {
                    ForceFieldKind::Wind => 0u32,
                    ForceFieldKind::Vortex => 1u32,
                    ForceFieldKind::RadialExplosion => 2u32,
                    ForceFieldKind::GravityZone => 3u32,
                };
                force_fields.push(ForceFieldGpu {
                    pos_radius: [pos.x, pos.y, pos.z, ff.radius.max(0.1)],
                    dir_strength: [dir.x, dir.y, dir.z, ff.strength],
                    kind_enabled: [kind_u, if ff.enabled { 1 } else { 0 }, 0, 0],
                });
            }
        }

        // Cloth sheets are always simulated in step 5 below
        if world.ecs.get::<&ClothSheetComp>(e).is_ok() {
            continue;
        }

        if let Ok(mpm) = world.ecs.get::<&MpmBodyComp>(e) {
            let mpm_c = (*mpm).clone();
            if world.ecs.get::<&DestructibleVoxelComp>(e).is_ok() {
                mpm_voxel_entities.push((id, mpm_c));
            } else if world.ecs.get::<&SplatAssetRefComp>(e).is_ok()
                || world.ecs.get::<&SpriteExtrudeComp>(e).is_ok()
            {
                mpm_external_entities.push((id, mpm_c));
            } else if let Ok(sdf) = world.ecs.get::<&ProceduralSdfComp>(e) {
                mpm_sdf_entities.push((id, (*sdf).clone(), mpm_c));
            } else if let Ok(pv) = world.ecs.get::<&ParticleVolumeComp>(e) {
                mpm_emitter_entities.push((id, (*pv).clone(), mpm_c));
            }
            continue;
        }

        // Defer static heightfield TerrainComp & static DestructibleVoxelComp to Step 7 (tail of `splats`)
        // so runtime Play-mode craters & voxel carvings sit cleanly after all MPM particle `splat_idx`!
        if world.ecs.get::<&TerrainComp>(e).is_ok() {
            terrain_entities.push(id);
            continue;
        }
        if world.ecs.get::<&DestructibleVoxelComp>(e).is_ok() {
            static_voxel_entities.push(id);
            continue;
        }

        // Static non-MPM entity (standalone SDF, CsgGroupComp, static ParticleVolume, or static external .ply/.splat)
        if let Some((aid, model, ext_mat, is_external)) =
            resolve_entity_local_asset(world, id, asset_server, res)
        {
            if let Some(asset) = asset_server.get(aid) {
                if !asset.splats.is_empty() {
                    let skinned_rig = world
                        .ecs
                        .get::<&SkeletonComp>(e)
                        .ok()
                        .filter(|sk| sk.skinned && !sk.rig.bones.is_empty())
                        .map(|sk| sk.rig.clone());
                    let inst_idx = instances.len() as u32;
                    entity_to_instance.insert(id, inst_idx);
                    static_rest_models.insert(id, model);
                    if let Some(rig) = skinned_rig {
                        // Continuous GPU-skinned entity: keep rest splats in entity-local space so
                        // `GpuSplatSkinner` applies `skin_matrices` cleanly while `GpuInstance.model`
                        // handles root world transform!
                        instances.push(GpuInstance::from_transform(id.0, model, true));
                        skinned_entity_ids.insert(id);
                        let splat_offset = splats.len() as u32;
                        let mut local_pts = Vec::with_capacity(asset.splats.len());
                        for ls in &asset.splats {
                            let mut s = *ls;
                            if is_external {
                                if let Some(ref m) = ext_mat {
                                    apply_pixel_material_to_external_splat(&mut s, m);
                                }
                            }
                            local_pts.push(s.position());
                            splats.push(s);
                            splat_instance_ids.push(inst_idx);
                        }
                        let weights = rig.compute_skin_weights_batch(&local_pts);
                        skinned_bindings.push(SkinnedSplatBinding {
                            entity_id: id,
                            splat_offset,
                            splat_count: asset.splats.len() as u32,
                            bone_count: rig.bones.len() as u32,
                            weights,
                        });
                    } else {
                        instances.push(GpuInstance::identity_live(id.0));
                        let is_identity = model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
                        for ls in &asset.splats {
                            let mut s = if is_identity { *ls } else { ls.transformed(model) };
                            if is_external {
                                if let Some(ref m) = ext_mat {
                                    apply_pixel_material_to_external_splat(&mut s, m);
                                }
                            }
                            splats.push(s);
                            splat_instance_ids.push(inst_idx);
                        }
                    }
                }
            }
        }
    }

    // SoA MPM particle arrays
    struct ParticleBuilder {
        pos_mass: Vec<[f32; 4]>,
        vel_jp: Vec<[f32; 4]>,
        deform_f: Vec<[f32; 4]>,
        affine_c: Vec<[f32; 4]>,
        rest_cov: Vec<[f32; 4]>,
        rot_norm: Vec<[f32; 4]>,
        rigid_rest_offset: Vec<[f32; 4]>,
    }

    impl ParticleBuilder {
        fn new() -> Self {
            Self {
                pos_mass: Vec::new(),
                vel_jp: Vec::new(),
                deform_f: Vec::new(),
                affine_c: Vec::new(),
                rest_cov: Vec::new(),
                rot_norm: Vec::new(),
                rigid_rest_offset: Vec::new(),
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn push(
            &mut self,
            splat_idx: u32,
            splat: &SplatGpu,
            mpm: &MpmBodyComp,
            body_id: u32,
            is_visible: bool,
            is_pinned: bool,
            mass: f32,
            vol0: f32,
        ) {
            let pos = splat.position();
            let (normal, _) = unpack_normal_anim(splat.anim_extra[3]);
            let cov = splat.cov3d();

            let e_mod = mpm.youngs_modulus.clamp(50.0, 25_000.0);
            let nu = mpm.poissons_ratio.clamp(0.05, 0.46);
            let mu = e_mod / (2.0 * (1.0 + nu));
            let lambda = (e_mod * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
            let sin_phi = mpm.friction_angle_deg.clamp(5.0, 60.0).to_radians().sin();

            let flags =
                (if is_visible { 1u32 } else { 0u32 }) | (if is_pinned { 2u32 } else { 0u32 });
            let meta_bits =
                ((mpm.material as u32) & 0xF) | ((body_id & 0xFFF) << 4) | ((flags & 0xFF) << 16);

            self.pos_mass.push([pos.x, pos.y, pos.z, mass]);
            self.vel_jp.push([
                mpm.initial_velocity[0],
                mpm.initial_velocity[1],
                mpm.initial_velocity[2],
                1.0,
            ]);

            // 3x vec4 for F = I3 + (mu, lambda, vol0) packed in .w
            self.deform_f.push([1.0, 0.0, 0.0, mu]);
            self.deform_f.push([0.0, 1.0, 0.0, lambda]);
            self.deform_f.push([0.0, 0.0, 1.0, vol0]);

            // 3x vec4 for C = 0 + (yield_c, yield_s, sin_phi) packed in .w
            self.affine_c
                .push([0.0, 0.0, 0.0, mpm.yield_compress.clamp(0.005, 0.25)]);
            self.affine_c
                .push([0.0, 0.0, 0.0, mpm.yield_stretch.clamp(0.002, 0.15)]);
            self.affine_c.push([0.0, 0.0, 0.0, sin_phi]);

            self.rest_cov.push([cov[0], cov[1], cov[2], cov[3]]);
            self.rest_cov.push([
                cov[4],
                cov[5],
                f32::from_bits(splat_idx),
                f32::from_bits(meta_bits),
            ]);

            self.rot_norm.push([0.0, 0.0, 0.0, 1.0]); // identity quat
            self.rot_norm
                .push([normal.x, normal.y, normal.z, splat.pos_density[3]]);
            self.rigid_rest_offset
                .push([0.0, 0.0, 0.0, f32::from_bits(0xFFFF_FFFF)]);
        }
    }

    let mut pb = ParticleBuilder::new();
    let mut rigid_bodies = Vec::new();
    let mut cloth_sheets = Vec::new();

    // 3. MPM SDF Solids (reusing cached local-space surface + interior SplatAssets from AssetServer!)
    for (id, sdf, mpm) in mpm_sdf_entities {
        let Some((surf_aid, model, _, _)) =
            resolve_entity_local_asset(world, id, asset_server, res)
        else {
            continue;
        };
        let eff_res = sdf.res_override.unwrap_or(res).clamp(0.05, 0.35);
        let interior_aid = if mpm.fill_interior {
            let e = world.hecs_entity(id);
            let name = e
                .and_then(|he| world.ecs.get::<&Name>(he).ok().map(|n| n.0.clone()))
                .unwrap_or_else(|| format!("MpmSolid_{}", id.0));
            let h = hash_mpm_interior(&sdf.shape, &sdf.modifiers, eff_res);
            Some(asset_server.get_or_bake_procedural(
                h,
                format!("{name}::mpm_interior"),
                || bake_local_sdf_interior(&sdf.shape, &sdf.modifiers, eff_res),
            ))
        } else {
            None
        };

        let inst_idx = instances.len() as u32;
        instances.push(GpuInstance::identity_live(id.0));
        entity_to_instance.insert(id, inst_idx);
        mpm_entity_ids.insert(id);
        let is_rigid = matches!(
            mpm.material,
            MpmMaterialKind::DynamicRigid | MpmMaterialKind::KinematicRigid
        );
        let body_id = if is_rigid {
            rigid_bodies.len() as u32
        } else {
            0
        };
        let p_start = pb.pos_mass.len();
        let vol0 = (eff_res * eff_res * eff_res).max(1e-5);
        let p_mass = (mpm.density.max(0.1) * vol0 * 80.0)
            * if mpm.material == MpmMaterialKind::KinematicRigid {
                8.0
            } else {
                1.0
            };
        let is_identity = model.abs_diff_eq(Mat4::IDENTITY, 1e-5);

        if let Some(surf_asset) = asset_server.get(surf_aid) {
            for ls in &surf_asset.splats {
                let s = if is_identity { *ls } else { ls.transformed(model) };
                let is_vis = s.pos_density[3] > 0.001;
                let splat_idx = splats.len() as u32;
                splats.push(s);
                splat_instance_ids.push(inst_idx);
                pb.push(splat_idx, &s, &mpm, body_id, is_vis, false, p_mass, vol0);
            }
        }
        if let Some(int_aid) = interior_aid {
            if let Some(int_asset) = asset_server.get(int_aid) {
                for ls in &int_asset.splats {
                    let s = if is_identity { *ls } else { ls.transformed(model) };
                    let splat_idx = splats.len() as u32;
                    splats.push(s);
                    splat_instance_ids.push(inst_idx);
                    pb.push(splat_idx, &s, &mpm, body_id, false, false, p_mass, vol0);
                }
            }
        }

        let p_count = pb.pos_mass.len() - p_start;
        if is_rigid && p_count > 0 {
            let mut sum_mx = Vec3::ZERO;
            let mut total_m = 0.0f32;
            for pm in &pb.pos_mass[p_start..p_start + p_count] {
                sum_mx += Vec3::new(pm[0], pm[1], pm[2]) * pm[3];
                total_m += pm[3];
            }
            let com = sum_mx / total_m.max(1e-5);
            for i in p_start..p_start + p_count {
                let p = Vec3::new(pb.pos_mass[i][0], pb.pos_mass[i][1], pb.pos_mass[i][2]);
                let off = p - com;
                pb.rigid_rest_offset[i] = [off.x, off.y, off.z, f32::from_bits(body_id)];
            }
            let is_kin = if mpm.material == MpmMaterialKind::KinematicRigid {
                1u32
            } else {
                0u32
            };
            rigid_bodies.push(RigidBodyGpu {
                com_mass: [com.x, com.y, com.z, total_m],
                vel_is_kinematic: [
                    mpm.initial_velocity[0],
                    mpm.initial_velocity[1],
                    mpm.initial_velocity[2],
                    is_kin as f32,
                ],
                quat: [0.0, 0.0, 0.0, 1.0],
                osc_amp_freq: [
                    mpm.kinematic_osc_amp[0],
                    mpm.kinematic_osc_amp[1],
                    mpm.kinematic_osc_amp[2],
                    mpm.kinematic_osc_freq,
                ],
                rest_com_pad: [com.x, com.y, com.z, 0.0],
                kin_vel_pad: [
                    mpm.kinematic_vel[0],
                    mpm.kinematic_vel[1],
                    mpm.kinematic_vel[2],
                    0.0,
                ],
                range: [p_start as u32, p_count as u32, is_kin, body_id],
            });
        }
    }

    // 4. MPM Particle Emitters (e.g. fluid volumes, sand piles) via AssetServer cache!
    for (id, pv, mpm) in mpm_emitter_entities {
        let Some((aid, model, _, _)) = resolve_entity_local_asset(world, id, asset_server, res)
        else {
            continue;
        };
        let Some(asset) = asset_server.get(aid) else {
            continue;
        };
        let inst_idx = instances.len() as u32;
        instances.push(GpuInstance::identity_live(id.0));
        entity_to_instance.insert(id, inst_idx);
        mpm_entity_ids.insert(id);
        let vol0 = (pv.radius * 1.4).powi(3).max(1e-5);
        let p_mass = mpm.density.max(0.1) * vol0 * 80.0;
        let is_identity = model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
        for ls in &asset.splats {
            let s = if is_identity { *ls } else { ls.transformed(model) };
            let splat_idx = splats.len() as u32;
            splats.push(s);
            splat_instance_ids.push(inst_idx);
            pb.push(splat_idx, &s, &mpm, 0, true, false, p_mass, vol0);
        }
    }

    // 3. Bake Unified 2D Cloth Sheets (MPM grid coupled + Jacobi-XPBD + Pin mask)
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(cloth) = world.ecs.get::<&ClothSheetComp>(e) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let mpm = world
            .ecs
            .get::<&MpmBodyComp>(e)
            .ok()
            .map(|m| (*m).clone())
            .unwrap_or_else(|| MpmBodyComp {
                material: MpmMaterialKind::Cloth,
                fill_interior: false,
                ..Default::default()
            });

        let sheet_id = cloth_sheets.len() as u32;
        let inst_idx = instances.len() as u32;
        instances.push(GpuInstance::identity_live(id.0));
        entity_to_instance.insert(id, inst_idx);
        mpm_entity_ids.insert(id);
        let p_start = pb.pos_mass.len() as u32;
        let cols = cloth.cols.max(2);
        let rows = cloth.rows.max(2);
        let sp = cloth.spacing.max(0.04);
        let half_w = (cols - 1) as f32 * sp * 0.5;
        let half_h = (rows - 1) as f32 * sp * 0.5;
        let vol0 = (sp * sp * sp * 0.5).max(1e-5);
        let p_mass = mpm.density.max(0.1) * vol0 * 60.0;

        let mat = world
            .ecs
            .get::<&PixelMaterialComp>(e)
            .ok()
            .map(|m| (*m).clone())
            .unwrap_or_default();
        let local_n = Vec3::Z;
        let (lt1, lt2) = tangent_basis(local_n);
        let local_cov = covariance_from_basis(lt1, lt2, local_n, sp * 0.68, sp * 0.68, sp * 0.18);
        let mut local_cloth_splats = Vec::with_capacity((cols * rows) as usize);
        let mut cloth_pinned = Vec::with_capacity((cols * rows) as usize);
        for r in 0..rows {
            for c in 0..cols {
                let local_p = Vec3::new(c as f32 * sp - half_w, half_h - r as f32 * sp, 0.0);
                let pinned = match cloth.pin_mode {
                    ClothPinMode::None => false,
                    ClothPinMode::TopEdge => r == 0,
                    ClothPinMode::TopCorners => r == 0 && (c == 0 || c + 1 == cols),
                    ClothPinMode::LeftEdge => c == 0,
                };
                let seed = ((r * cols + c) & 0xFF) as u8;
                local_cloth_splats.push(SplatGpu::new(
                    local_p,
                    mat.opacity.clamp(0.05, 1.0),
                    local_cov,
                    mat.color,
                    mat.ramp_id,
                    mat.outline_group_id,
                    mat.footprint,
                    seed,
                    local_n,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                ));
                cloth_pinned.push(pinned);
            }
        }
        apply_entity_paint_layer_in_place(world, id, &mut local_cloth_splats, 0);
        let is_identity = global.abs_diff_eq(Mat4::IDENTITY, 1e-5);
        for (ls, pinned) in local_cloth_splats.into_iter().zip(cloth_pinned.into_iter()) {
            let s = if is_identity { ls } else { ls.transformed(global) };
            let splat_idx = splats.len() as u32;
            splats.push(s);
            splat_instance_ids.push(inst_idx);
            let mut cloth_mpm = mpm.clone();
            cloth_mpm.material = MpmMaterialKind::Cloth;
            pb.push(splat_idx, &s, &cloth_mpm, sheet_id, true, pinned, p_mass, vol0);
        }

        cloth_sheets.push(ClothSheetGpu {
            particle_start: p_start,
            cols,
            rows,
            pin_mode: cloth.pin_mode as u32,
            params: [
                sp,
                cloth.stretch_stiffness.clamp(0.1, 1.0),
                cloth.bend_stiffness.clamp(0.0, 0.8),
                cloth.tear_stretch_ratio.max(0.0),
            ],
        });
    }

    // 6. Imported external SplatAssetRefComp entities with MpmBodyComp (static external props were
    //    already assembled in step 2 via AssetServer; resolves persistent source_uri first & applies
    //    PixelMaterialComp identically to Edit mode!)
    for (id, mpm) in mpm_external_entities {
        let Some((aid, global, ext_mat, is_external)) =
            resolve_entity_local_asset(world, id, asset_server, res)
        else {
            continue;
        };
        let Some(asset) = asset_server.get(aid) else {
            continue;
        };
        let inst_idx = instances.len() as u32;
        instances.push(GpuInstance::identity_live(id.0));
        entity_to_instance.insert(id, inst_idx);
        mpm_entity_ids.insert(id);
        let is_rigid = matches!(
            mpm.material,
            MpmMaterialKind::DynamicRigid | MpmMaterialKind::KinematicRigid
        );
        let body_id = if is_rigid {
            rigid_bodies.len() as u32
        } else {
            0
        };
        let p_start = pb.pos_mass.len();
        let vol0 = (res * res * res).max(1e-5);
        let p_mass = (mpm.density.max(0.1) * vol0 * 80.0)
            * if mpm.material == MpmMaterialKind::KinematicRigid {
                8.0
            } else {
                1.0
            };
        let is_identity = global.abs_diff_eq(Mat4::IDENTITY, 1e-5);
        for ls in &asset.splats {
            let mut s = if is_identity { *ls } else { ls.transformed(global) };
            if is_external {
                if let Some(ref m) = ext_mat {
                    apply_pixel_material_to_external_splat(&mut s, m);
                }
            }
            let splat_idx = splats.len() as u32;
            splats.push(s);
            splat_instance_ids.push(inst_idx);
            pb.push(splat_idx, &s, &mpm, body_id, true, false, p_mass, vol0);
        }
        let p_count = pb.pos_mass.len() - p_start;
        if is_rigid && p_count > 0 {
            let mut sum_mx = Vec3::ZERO;
            let mut total_m = 0.0f32;
            for pm in &pb.pos_mass[p_start..p_start + p_count] {
                sum_mx += Vec3::new(pm[0], pm[1], pm[2]) * pm[3];
                total_m += pm[3];
            }
            let com = sum_mx / total_m.max(1e-5);
            for i in p_start..p_start + p_count {
                let p = Vec3::new(pb.pos_mass[i][0], pb.pos_mass[i][1], pb.pos_mass[i][2]);
                let off = p - com;
                pb.rigid_rest_offset[i] = [off.x, off.y, off.z, f32::from_bits(body_id)];
            }
            let is_kin = if mpm.material == MpmMaterialKind::KinematicRigid {
                1u32
            } else {
                0u32
            };
            rigid_bodies.push(RigidBodyGpu {
                com_mass: [com.x, com.y, com.z, total_m],
                vel_is_kinematic: [
                    mpm.initial_velocity[0],
                    mpm.initial_velocity[1],
                    mpm.initial_velocity[2],
                    is_kin as f32,
                ],
                quat: [0.0, 0.0, 0.0, 1.0],
                osc_amp_freq: [
                    mpm.kinematic_osc_amp[0],
                    mpm.kinematic_osc_amp[1],
                    mpm.kinematic_osc_amp[2],
                    mpm.kinematic_osc_freq,
                ],
                rest_com_pad: [com.x, com.y, com.z, 0.0],
                kin_vel_pad: [
                    mpm.kinematic_vel[0],
                    mpm.kinematic_vel[1],
                    mpm.kinematic_vel[2],
                    0.0,
                ],
                range: [p_start as u32, p_count as u32, is_kin, body_id],
            });
        }
    }

    // 6b. Dynamic MPM DestructibleVoxelComp entities (e.g., detached Teardown DebrisIsland rigid bodies!)
    for (id, mpm) in mpm_voxel_entities {
        let Some(resolved) = resolve_entity_destruct_bricks(world, id, asset_server, false) else {
            continue;
        };
        let inst_idx = instances.len() as u32;
        instances.push(GpuInstance::identity_live(id.0));
        entity_to_instance.insert(id, inst_idx);
        mpm_entity_ids.insert(id);
        let is_rigid = matches!(
            mpm.material,
            MpmMaterialKind::DynamicRigid | MpmMaterialKind::KinematicRigid
        );
        let body_id = if is_rigid {
            rigid_bodies.len() as u32
        } else {
            0
        };
        let p_start = pb.pos_mass.len();
        let vol0 = (res * res * res).max(1e-5);
        let p_mass = (mpm.density.max(0.1) * vol0 * 90.0)
            * if mpm.material == MpmMaterialKind::KinematicRigid {
                8.0
            } else {
                1.0
            };
        let is_identity = resolved.model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
        let mut local_brick_splats = Vec::new();
        for &aid in &resolved.brick_asset_ids {
            if let Some(asset) = asset_server.get(aid) {
                local_brick_splats.extend_from_slice(&asset.splats);
            }
        }
        apply_entity_paint_layer_in_place(world, id, &mut local_brick_splats, 0);
        for ls in local_brick_splats {
            let s = if is_identity {
                ls
            } else {
                ls.transformed(resolved.model)
            };
            let splat_idx = splats.len() as u32;
            splats.push(s);
            splat_instance_ids.push(inst_idx);
            pb.push(splat_idx, &s, &mpm, body_id, true, false, p_mass, vol0);
        }
        let p_count = pb.pos_mass.len() - p_start;
        if is_rigid && p_count > 0 {
            let mut sum_mx = Vec3::ZERO;
            let mut total_m = 0.0f32;
            for pm in &pb.pos_mass[p_start..p_start + p_count] {
                sum_mx += Vec3::new(pm[0], pm[1], pm[2]) * pm[3];
                total_m += pm[3];
            }
            let com = sum_mx / total_m.max(1e-5);
            for i in p_start..p_start + p_count {
                let p = Vec3::new(pb.pos_mass[i][0], pb.pos_mass[i][1], pb.pos_mass[i][2]);
                let off = p - com;
                pb.rigid_rest_offset[i] = [off.x, off.y, off.z, f32::from_bits(body_id)];
            }
            let is_kin = if mpm.material == MpmMaterialKind::KinematicRigid {
                1u32
            } else {
                0u32
            };
            rigid_bodies.push(RigidBodyGpu {
                com_mass: [com.x, com.y, com.z, total_m],
                vel_is_kinematic: [
                    mpm.initial_velocity[0],
                    mpm.initial_velocity[1],
                    mpm.initial_velocity[2],
                    is_kin as f32,
                ],
                quat: [0.0, 0.0, 0.0, 1.0],
                osc_amp_freq: [
                    mpm.kinematic_osc_amp[0],
                    mpm.kinematic_osc_amp[1],
                    mpm.kinematic_osc_amp[2],
                    mpm.kinematic_osc_freq,
                ],
                rest_com_pad: [com.x, com.y, com.z, 0.0],
                kin_vel_pad: [
                    mpm.kinematic_vel[0],
                    mpm.kinematic_vel[1],
                    mpm.kinematic_vel[2],
                    0.0,
                ],
                range: [p_start as u32, p_count as u32, is_kin, body_id],
            });
        }
    }

    // 7. Tail-packed static heightfield `TerrainComp` & `DestructibleVoxelComp` entities (strictly after all MPM particles!)
    let terrain_tail_splat_offset = splats.len() as u32;
    for id in terrain_entities {
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Some(resolved) = resolve_entity_terrain_chunks(world, id, asset_server, false) {
            let inst_idx = instances.len() as u32;
            instances.push(GpuInstance::identity_live(id.0));
            entity_to_instance.insert(id, inst_idx);
            static_rest_models.insert(id, resolved.model);
            let is_identity = resolved.model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
            let splat_offset = splats.len() as u32;
            let mut local_chunk_splats: Vec<SplatGpu> = Vec::new();
            let mut reactions: Vec<u8> = Vec::new();
            for &aid in &resolved.chunk_asset_ids {
                if let Some(asset) = asset_server.get(aid) {
                    local_chunk_splats.extend_from_slice(&asset.splats);
                    if resolved.trails_enabled {
                        for i in 0..asset.splats.len() {
                            reactions.push(asset.extra_meta.get(i).copied().unwrap_or(0));
                        }
                    }
                }
            }
            apply_entity_paint_layer_in_place(world, id, &mut local_chunk_splats, 0);
            for ls in local_chunk_splats {
                let s = if is_identity {
                    ls
                } else {
                    ls.transformed(resolved.model)
                };
                splats.push(s);
                splat_instance_ids.push(inst_idx);
            }
            let splat_count = (splats.len() as u32).saturating_sub(splat_offset);
            if resolved.trails_enabled && splat_count > 0 {
                terrain_trail_bindings.push(TerrainTrailBinding {
                    entity_id: id,
                    splat_offset,
                    splat_count,
                    reactions,
                    model: resolved.model,
                    is_world_space: true,
                    ripple_speed: resolved.ripple_speed,
                    print_depth: resolved.print_depth,
                    press_displacement: resolved.press_displacement,
                });
            }
            if splat_count > 0 {
                chemistry_surface_bindings.push(ChemistrySurfaceBinding {
                    entity_id: id,
                    splat_offset,
                    splat_count,
                    model: resolved.model,
                    is_world_space: true,
                    reactivity: 0b111,
                });
            }
            if terrain_field.is_none() {
                if let Ok(tc) = world.ecs.get::<&TerrainComp>(e) {
                    terrain_field = Some(extract_mpm_terrain_field(&tc, resolved.model));
                }
            }
        }
    }
    for id in static_voxel_entities {
        if let Some(resolved) = resolve_entity_destruct_bricks(world, id, asset_server, false) {
            let inst_idx = instances.len() as u32;
            instances.push(GpuInstance::identity_live(id.0));
            entity_to_instance.insert(id, inst_idx);
            static_rest_models.insert(id, resolved.model);
            let is_identity = resolved.model.abs_diff_eq(Mat4::IDENTITY, 1e-5);
            let splat_offset = splats.len() as u32;
            let mut local_brick_splats: Vec<SplatGpu> = Vec::new();
            for &aid in &resolved.brick_asset_ids {
                if let Some(asset) = asset_server.get(aid) {
                    local_brick_splats.extend_from_slice(&asset.splats);
                }
            }
            apply_entity_paint_layer_in_place(world, id, &mut local_brick_splats, 0);
            for ls in local_brick_splats {
                let s = if is_identity {
                    ls
                } else {
                    ls.transformed(resolved.model)
                };
                splats.push(s);
                splat_instance_ids.push(inst_idx);
            }
            let splat_count = (splats.len() as u32).saturating_sub(splat_offset);
            if splat_count > 0 {
                chemistry_surface_bindings.push(ChemistrySurfaceBinding {
                    entity_id: id,
                    splat_offset,
                    splat_count,
                    model: resolved.model,
                    is_world_space: true,
                    reactivity: 0b111,
                });
            }
        }
    }

    if instances.is_empty() {
        instances.push(GpuInstance::identity_live(0));
    }

    // Build GPU PBR material table for every MPM and static instance in this world
    let mut materials = vec![MaterialGpu::default()];
    for inst in &mut instances {
        let eid = EntityId(inst.entity_id());
        if eid.0 == 0 {
            continue;
        }
        let (mat_base, per_splat_mat) =
            emit_entity_materials(world, eid, &mut materials, None, false);
        // External `.ply`/`.splat` MPM entities already applied `apply_pixel_material_to_external_splat`
        // (preserving per-splat opacity variation); keep `override_meta` enabled for unpainted procedural
        // entities (SDF, ParticleVolume, Cloth) so live Footprint/Ramp/Outline/Opacity edits take effect!
        let preserve_per_splat_meta = world
            .hecs_entity(eid)
            .map(|e| {
                world.ecs.get::<&SplatAssetRefComp>(e).is_ok()
                    || world.ecs.get::<&TerrainComp>(e).is_ok()
                    || world.ecs.get::<&DestructibleVoxelComp>(e).is_ok()
                    || world.ecs.get::<&SpriteExtrudeComp>(e).is_ok()
            })
            .unwrap_or(false);
        if preserve_per_splat_meta {
            if let Some(m) = materials.get_mut(mat_base as usize) {
                m.packed_ext[2] &= 0xFFFF;
            }
        }
        *inst = inst.with_material_id(mat_base, per_splat_mat);
    }

    let (mut bmin, mut bmax) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for (s, &inst_idx) in splats.iter().zip(splat_instance_ids.iter()) {
        let mut p = s.position();
        if let Some(inst) = instances.get(inst_idx as usize) {
            if !inst.is_world_space_live() {
                let m = Mat4::from_cols_array_2d(&inst.model);
                p = m.transform_point3(p);
            }
        }
        bmin = bmin.min(p);
        bmax = bmax.max(p);
    }
    if !bmin.is_finite() || !bmax.is_finite() {
        let (fb_min, fb_max) = compute_bounds(&splats);
        bmin = fb_min;
        bmax = fb_max;
    }
    let mut wb = WorldBuffer::from_splats(world.meta.name.clone(), splats);
    wb.bounds_min = bmin;
    wb.bounds_max = bmax;
    wb.background = world.meta.background;
    wb.default_palette = world.meta.default_palette.clone();

    let ParticleBuilder {
        pos_mass,
        vel_jp,
        deform_f,
        affine_c,
        rest_cov,
        rot_norm,
        rigid_rest_offset,
    } = pb;

    let floor_y = terrain_field
        .as_ref()
        .map(|tf| (tf.min_y - 2.0).min(-1.0))
        .unwrap_or(0.0);

    let (domain_min, domain_size) = if pos_mass.is_empty() {
        if let Some(ref tf) = terrain_field {
            let size = tf.size_x.max(tf.size_z).clamp(8.0, 22.0);
            (
                [tf.min_x, (tf.min_y - 2.2).min(-1.5), tf.min_z],
                size,
            )
        } else {
            ([-4.0, -1.2, -4.0], 8.0)
        }
    } else {
        let mut pmin = Vec3::splat(f32::INFINITY);
        let mut pmax = Vec3::splat(f32::NEG_INFINITY);
        for pm in &pos_mass {
            let p = Vec3::new(pm[0], pm[1], pm[2]);
            pmin = pmin.min(p);
            pmax = pmax.max(p);
        }
        let mut min_y = (pmin.y - 1.2).min(-1.2);
        if let Some(ref tf) = terrain_field {
            min_y = min_y.min(tf.min_y - 2.2);
            // Expand horizontal MPM domain to cover the valley beneath the MPM particles
            // (capped to +-10m around particle center so 64^3 grid dx stays crisp).
            let p_center = (pmin + pmax) * 0.5;
            let tx0 = tf.min_x.max(p_center.x - 10.0);
            let tx1 = (tf.min_x + tf.size_x).min(p_center.x + 10.0);
            let tz0 = tf.min_z.max(p_center.z - 10.0);
            let tz1 = (tf.min_z + tf.size_z).min(p_center.z + 10.0);
            if tx1 > tx0 {
                pmin.x = pmin.x.min(tx0);
                pmax.x = pmax.x.max(tx1);
            }
            if tz1 > tz0 {
                pmin.z = pmin.z.min(tz0);
                pmax.z = pmax.z.max(tz1);
            }
            pmax.y = pmax.y.max(tf.max_y + 1.0);
        }
        let span = (pmax - pmin).max_element().max(pmax.y - min_y);
        let size = (span + 3.0).max(8.0);
        let center = (pmin + pmax) * 0.5;
        ([center.x - size * 0.5, min_y, center.z - size * 0.5], size)
    };

    MpmBuildOutput {
        world_buffer: wb,
        splat_instance_ids,
        instances,
        entity_to_instance,
        mpm_entity_ids,
        static_rest_models,
        skinned_entity_ids,
        skinned_bindings,
        terrain_trail_bindings,
        chemistry_surface_bindings,
        terrain_field,
        terrain_tail_splat_offset,
        materials,
        pos_mass,
        vel_jp,
        deform_f,
        affine_c,
        rest_cov,
        rot_norm,
        rigid_rest_offset,
        rigid_bodies,
        cloth_sheets,
        force_fields,
        colliders,
        domain_min,
        domain_size,
        floor_y,
    }
}

fn hash_mpm_interior(shape: &SdfShape, modifiers: &[SdfModifier], res: f32) -> u64 {
    let mut h = DefaultHasher::new();
    "mpm_interior_v2".hash(&mut h);
    res.to_bits().hash(&mut h);
    let shape_bytes = format!("{shape:?}|{modifiers:?}");
    shape_bytes.hash(&mut h);
    h.finish()
}

/// Bake hidden volumetric interior support particles (`density = 0.0`) in local SDF space so they
/// can be cached once per `(SdfShape, modifiers, res)` in `AssetServer` and reused across Transform moves!
/// Interior particles are never rendered (`density = 0.0`, skipped in `mpm_sync.wgsl`).
fn bake_local_sdf_interior(shape: &SdfShape, modifiers: &[SdfModifier], res: f32) -> Vec<SplatGpu> {
    let mat = PixelMaterialComp::default();
    let local_ext = bounds_with_modifiers(shape, modifiers);
    let bmin = -local_ext;
    let bmax = local_ext;
    let step = (res * 1.15).max(0.06);
    let nx = (((bmax.x - bmin.x) / step).ceil() as usize).clamp(1, 64);
    let ny = (((bmax.y - bmin.y) / step).ceil() as usize).clamp(1, 64);
    let nz = (((bmax.z - bmin.z) / step).ceil() as usize).clamp(1, 64);

    let cov = covariance_from_basis(Vec3::X, Vec3::Z, Vec3::Y, step * 0.5, step * 0.5, step * 0.5);
    let mut out = Vec::new();
    for iz in 0..=nz {
        let z = bmin.z + iz as f32 * step;
        for iy in 0..=ny {
            let y = bmin.y + iy as f32 * step;
            for ix in 0..=nx {
                let x = bmin.x + ix as f32 * step;
                let loc = Vec3::new(x, y, z);
                let d = eval_shape_with_modifiers(shape, modifiers, loc);
                if d < -res * 0.55 {
                    out.push(SplatGpu::new(
                        loc,
                        0.0,
                        cov,
                        mat.color,
                        mat.ramp_id,
                        mat.outline_group_id,
                        mat.footprint,
                        0,
                        Vec3::Y,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    ));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ecs::world::{EntityBlueprint, SceneMeta};
    use engine_splat::types::{FootprintShape, unpack_kind_footprint, unpack_rgb_ramp};

    #[test]
    fn mpm_resolves_external_splat_by_uri_with_material_parity() {
        let mut assets = AssetServer::new();
        // Insert an unrelated dummy asset that takes AssetId(1)
        let dummy_splat = SplatGpu::new(
            Vec3::new(-99.0, -99.0, -99.0),
            1.0,
            [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
            [255, 0, 0],
            0,
            1,
            FootprintShape::SoftGaussian,
            0,
            Vec3::Y,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        let stale_id = assets.insert_raw("dummy", None, vec![dummy_splat]);

        // Insert the real target asset under a persistent URI (gets AssetId(2))
        let real_splat = SplatGpu::new(
            Vec3::new(0.25, 0.5, -0.25),
            0.8,
            [0.01, 0.0, 0.0, 0.01, 0.0, 0.01],
            [200, 100, 50],
            0,
            1,
            FootprintShape::SoftGaussian,
            0,
            Vec3::Y,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        );
        let _real_id = assets.insert_raw(
            "mpm_prop",
            Some("virtual://mpm_prop.splat".to_string()),
            vec![real_splat],
        );

        let mut world = GameWorld::new(SceneMeta {
            name: "ExternalMpmTest".into(),
            ..Default::default()
        });
        world.spawn_blueprint(EntityBlueprint {
            name: "ImportedProp".into(),
            transform: Transform {
                pos: [1.0, 2.0, 3.0],
                rot_deg: [0.0; 3],
                scale: [1.0; 3],
            },
            splat_asset: Some(SplatAssetRefComp {
                asset: stale_id,
                source_uri: Some("virtual://mpm_prop.splat".into()),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [10, 220, 80],
                color_alt: None,
                color_noise: 0.0,
                ramp_id: 2,
                footprint: FootprintShape::Square,
                opacity: 0.5,
                outline_group_id: 7,
                tint_override: true,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Elastic,
                ..Default::default()
            }),
            ..Default::default()
        });
        world.rebuild_children_and_transforms();

        let out = build_mpm_world_with_assets(&world, Some(&mut assets), None);
        assert_eq!(out.pos_mass.len(), 1, "expected 1 MPM particle from real URI asset");
        assert_eq!(out.world_buffer.splats.len(), 1);
        let s = &out.world_buffer.splats[0];
        // Transformed position: (0.25, 0.5, -0.25) + (1, 2, 3)
        assert!((s.pos_density[0] - 1.25).abs() < 1e-4);
        assert!((s.pos_density[1] - 2.5).abs() < 1e-4);
        assert!((s.pos_density[2] - 2.75).abs() < 1e-4);
        // Material parity: tint_override=true -> [10, 220, 80], opacity scaled 0.8 * 0.5 = 0.4, outline_group_id=7
        assert_eq!(unpack_rgb_ramp(s.cov0_color[3]), ([10, 220, 80], 2));
        assert!((s.pos_density[3] - 0.4).abs() < 1e-4);
        let (kind_id, footprint, _seed) = unpack_kind_footprint(s.cov1_kind[3]);
        assert_eq!(kind_id, 7);
        assert_eq!(footprint, FootprintShape::Square);
    }

    #[test]
    fn mpm_procedural_particle_volume_keeps_live_override_meta_for_footprint_edits() {
        let mut assets = AssetServer::new();
        let mut world = GameWorld::new(SceneMeta::default());
        let id = world.spawn_blueprint(EntityBlueprint {
            name: "WaterSplash".into(),
            particle_volume: Some(ParticleVolumeComp {
                half_extents: [0.5, 0.3, 0.5],
                count: 64,
                radius: 0.09,
                seed: 42,
            }),
            material: Some(PixelMaterialComp {
                color: [44, 232, 245],
                ramp_id: 3,
                footprint: FootprintShape::HardDisc,
                opacity: 0.95,
                outline_group_id: 7,
                ..Default::default()
            }),
            mpm_body: Some(MpmBodyComp {
                material: MpmMaterialKind::Fluid,
                ..Default::default()
            }),
            ..Default::default()
        });
        world.rebuild_children_and_transforms();

        // Warm AssetServer cache with initial HardDisc footprint
        let _initial = build_mpm_world_with_assets(&world, Some(&mut assets), None);

        // Live edit footprint/ramp/outline/opacity (does not invalidate AssetServer cache)
        {
            let e = world.hecs_entity(id).unwrap();
            let mut m = world.ecs.get::<&mut PixelMaterialComp>(e).unwrap();
            m.footprint = FootprintShape::Square;
            m.ramp_id = 6;
            m.outline_group_id = 12;
            m.opacity = 0.6;
        }
        let updated = build_mpm_world_with_assets(&world, Some(&mut assets), None);
        let inst = updated
            .instances
            .iter()
            .find(|i| i.entity_id() == id.0)
            .expect("WaterSplash instance");
        let mat_gpu = updated.materials[inst.material_id() as usize];
        // Bit 16 of packed_ext[2] is `override_meta` — must remain 1 so GPU uses live Footprint/Ramp/Outline/Opacity!
        assert_ne!(
            (mat_gpu.packed_ext[2] >> 16) & 1,
            0,
            "procedural MPM entity must keep override_meta enabled"
        );
        assert_eq!(
            (mat_gpu.packed_ext[1] >> 16) & 7,
            FootprintShape::Square as u32
        );
        assert_eq!((mat_gpu.packed_ext[1] >> 20) & 0xF, 6);
        assert_eq!(mat_gpu.packed_ext[2] & 0xFFFF, 12);
        assert!((mat_gpu.base_color_opacity[3] - 0.6).abs() < 1e-4);
    }

    #[test]
    fn extract_mpm_terrain_field_rotates_heights_and_flow_into_world_space() {
        use engine_terrain::{TerrainComp, TerrainGenConfig};

        let mut tc = TerrainComp::new(TerrainGenConfig {
            grid_x: 17,
            grid_z: 17,
            chunk_size: 16,
            cell_size: 0.25,
            amplitude: 0.0,
            terrace_steps: None,
            water_level: Some(1.0),
            ..Default::default()
        });
        tc.scatter_rules.clear();
        // Local slope rises along +X (`h = 0.5 * x`), local flow points along +X (`[2.0, 0.0]`)
        for iz in 0..17u32 {
            for ix in 0..17u32 {
                let x = -2.0 + ix as f32 * 0.25;
                let flat = iz * 17 + ix;
                tc.height_deltas.insert(flat, 0.5 * x);
                tc.flow_overrides.insert(flat, [2.0, 0.0]);
            }
        }
        tc.reset_runtime_state();

        // Rotate +90 deg around Y: local +X -> world -Z!
        let rot_y90 = Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let field = extract_mpm_terrain_field(&tc, rot_y90);
        // Sample near world (0, -1.5) -> should be higher than world (0, +1.5)!
        let idx_neg_z = 2 * field.grid_x as usize + (field.grid_x as usize / 2);
        let idx_pos_z = (field.grid_z as usize - 3) * field.grid_x as usize + (field.grid_x as usize / 2);
        let h_neg_z = field.height_normal_rgba[idx_neg_z][0];
        let h_pos_z = field.height_normal_rgba[idx_pos_z][0];
        assert!(
            h_neg_z > h_pos_z + 0.5,
            "Rotated terrain field must rise along world -Z: h(-z)={h_neg_z:.3}, h(+z)={h_pos_z:.3}"
        );
        let mid_flow = field.flow_rgba[(field.grid_z as usize / 2) * field.grid_x as usize + (field.grid_x as usize / 2)];
        assert!(
            mid_flow[1] < -1.5 && mid_flow[0].abs() < 0.2,
            "Rotated local +X flow must point along world -Z, got {mid_flow:?}"
        );
    }
}
