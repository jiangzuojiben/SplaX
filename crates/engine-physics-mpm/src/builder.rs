use bytemuck::{Pod, Zeroable};
use engine_ecs::components::*;
use engine_ecs::world::GameWorld;
pub use engine_scene::scene_doc::preset_mpm_playground;
use engine_scene::scene_doc::collect_world_solids;
use engine_splat::baker::bake_scene_script;
use engine_splat::scene_script::{ParticleVolume, SceneScript, SolidNode};
use engine_splat::sdf::{CsgOp, SdfShape, world_to_local};
use engine_splat::types::{
    AnimMode, SplatGpu, WorldBuffer, compute_bounds, covariance_from_basis, tangent_basis,
    unpack_normal_anim,
};
use glam::{Mat4, Vec3};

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

/// CPU-prepared rest-state SoA buffers ready for upload to `MpmSolver` + unified `WorldBuffer`.
pub struct MpmBuildOutput {
    pub world_buffer: WorldBuffer,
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

/// Bake a `GameWorld` into BOTH a unified 64B `WorldBuffer` (static + MPM visible + hidden interior
/// volumetric particles) AND SoA rest-state MPM physics arrays (supporting all 6 materials, Dynamic
/// & Kinematic Rigid Bodies, Pinned/Tearing Cloth, ForceFields, and static SDF Colliders).
pub fn build_mpm_world(world: &GameWorld, res_override: Option<f32>) -> MpmBuildOutput {
    let res = res_override.unwrap_or(world.meta.default_res).clamp(0.05, 0.35);

    let mut static_solids = Vec::new();
    let mut static_emitters = Vec::new();
    let mut colliders = Vec::new();
    let mut force_fields = Vec::new();

    // Collect world-space solids with their owning EntityId
    let all_solids = collect_world_solids(world);
    let mut mpm_solid_entities: Vec<(EntityId, SolidNode, MpmBodyComp)> = Vec::new();

    for (id, _name, solid) in all_solids {
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Ok(mpm) = world.ecs.get::<&MpmBodyComp>(e) {
            mpm_solid_entities.push((id, solid, (*mpm).clone()));
        } else {
            // Static environment solid: bake statically + add conservative SDF collider for MPM particles
            if !matches!(solid.op, CsgOp::Subtract | CsgOp::SmoothSubtract { .. })
                && colliders.len() < MAX_COLLIDERS
            {
                let ext = solid.shape.local_half_extents() * Vec3::from(solid.scale).abs();
                let (shape_id, ext_vec) = match solid.shape {
                    SdfShape::Sphere { radius } => (
                        1.0f32,
                        [radius * solid.scale[0].abs(), 0.0, 0.0],
                    ),
                    _ => (2.0f32, ext.to_array()),
                };
                colliders.push(SdfColliderGpu {
                    pos_shape: [solid.pos[0], solid.pos[1], solid.pos[2], shape_id],
                    ext_friction: [ext_vec[0], ext_vec[1], ext_vec[2], 0.45],
                });
            }
            static_solids.push(solid);
        }
    }

    // Collect ForceFields & static/MPM emitters (skipping inactive nodes)
    let mut mpm_emitters: Vec<(ParticleVolume, MpmBodyComp)> = Vec::new();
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
        if let Ok(em) = world.ecs.get::<&ParticleEmitterComp>(e) {
            let mut vol = em.0.clone();
            if let Ok(g) = world.ecs.get::<&GlobalTransform>(e) {
                vol.center = g.0.transform_point3(Vec3::ZERO).to_array();
            }
            if let Ok(mpm) = world.ecs.get::<&MpmBodyComp>(e) {
                mpm_emitters.push((vol, (*mpm).clone()));
            } else {
                static_emitters.push(vol);
            }
        }
    }

    // Bake static scenery first
    let static_script = SceneScript {
        name: world.meta.name.clone(),
        default_res: res,
        default_palette: world.meta.default_palette.clone(),
        background: world.meta.background,
        solids: static_solids,
        emitters: static_emitters,
    };
    let mut splats = bake_scene_script(&static_script, Some(res)).splats;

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

    // 1. Bake MPM SDF Solids (with optional volumetric interior support particles!)
    for (_id, solid, mpm) in mpm_solid_entities {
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

        let baked_solid = bake_single_mpm_solid(&solid, res, mpm.fill_interior);
        let vol0 = (res * res * res).max(1e-5);
        let p_mass = (mpm.density.max(0.1) * vol0 * 80.0)
            * if mpm.material == MpmMaterialKind::KinematicRigid {
                8.0
            } else {
                1.0
            };

        for s in baked_solid {
            let is_vis = s.pos_density[3] > 0.001;
            let splat_idx = splats.len() as u32;
            splats.push(s);
            pb.push(splat_idx, &s, &mpm, body_id, is_vis, false, p_mass, vol0);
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

    // 2. Bake MPM Particle Emitters (e.g. fluid volumes, sand piles)
    for (vol, mpm) in mpm_emitters {
        let single = SceneScript {
            name: vol.name.clone(),
            default_res: res,
            default_palette: None,
            background: world.meta.background,
            solids: vec![],
            emitters: vec![vol.clone()],
        };
        let emitted = bake_scene_script(&single, Some(res)).splats;
        let vol0 = (vol.radius * 1.4).powi(3).max(1e-5);
        let p_mass = mpm.density.max(0.1) * vol0 * 80.0;
        for s in emitted {
            let splat_idx = splats.len() as u32;
            splats.push(s);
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
        let p_start = pb.pos_mass.len() as u32;
        let cols = cloth.cols.max(2);
        let rows = cloth.rows.max(2);
        let sp = cloth.spacing.max(0.04);
        let half_w = (cols - 1) as f32 * sp * 0.5;
        let half_h = (rows - 1) as f32 * sp * 0.5;
        let normal = global.transform_vector3(Vec3::Z).normalize_or_zero();
        let normal = if normal.length_squared() > 1e-4 {
            normal
        } else {
            Vec3::Z
        };
        let (t1, t2) = tangent_basis(normal);
        let cov = covariance_from_basis(t1, t2, normal, sp * 0.68, sp * 0.68, sp * 0.18);
        let vol0 = (sp * sp * sp * 0.5).max(1e-5);
        let p_mass = mpm.density.max(0.1) * vol0 * 60.0;

        for r in 0..rows {
            for c in 0..cols {
                let local_p = Vec3::new(c as f32 * sp - half_w, half_h - r as f32 * sp, 0.0);
                let pos = global.transform_point3(local_p);
                let pinned = match cloth.pin_mode {
                    ClothPinMode::None => false,
                    ClothPinMode::TopEdge => r == 0,
                    ClothPinMode::TopCorners => r == 0 && (c == 0 || c + 1 == cols),
                    ClothPinMode::LeftEdge => c == 0,
                };
                let seed = ((r * cols + c) & 0xFF) as u8;
                let s = SplatGpu::new(
                    pos,
                    0.98,
                    cov,
                    cloth.color,
                    cloth.ramp_id,
                    cloth.kind_id,
                    cloth.footprint,
                    seed,
                    normal,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
                let splat_idx = splats.len() as u32;
                splats.push(s);
                let mut cloth_mpm = mpm.clone();
                cloth_mpm.material = MpmMaterialKind::Cloth;
                pb.push(splat_idx, &s, &cloth_mpm, sheet_id, true, pinned, p_mass, vol0);
            }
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

    let (bmin, bmax) = compute_bounds(&splats);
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

    let (domain_min, domain_size) = if pos_mass.is_empty() {
        ([-4.0, -1.2, -4.0], 8.0)
    } else {
        let mut pmin = Vec3::splat(f32::INFINITY);
        let mut pmax = Vec3::splat(f32::NEG_INFINITY);
        for pm in &pos_mass {
            let p = Vec3::new(pm[0], pm[1], pm[2]);
            pmin = pmin.min(p);
            pmax = pmax.max(p);
        }
        let min_y = (pmin.y - 1.2).min(-1.2);
        let span = (pmax - pmin).max_element().max(pmax.y - min_y);
        let size = (span + 3.0).max(8.0);
        let center = (pmin + pmax) * 0.5;
        ([center.x - size * 0.5, min_y, center.z - size * 0.5], size)
    };

    MpmBuildOutput {
        world_buffer: wb,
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
        floor_y: 0.0,
    }
}

/// Bake a single MPM SDF solid: visible surface surfels + optional hidden interior support particles (`density = 0.0`).
fn bake_single_mpm_solid(node: &SolidNode, res: f32, fill_interior: bool) -> Vec<SplatGpu> {
    let single_script = SceneScript {
        name: node.name.clone(),
        default_res: res,
        default_palette: None,
        background: [0.0; 3],
        solids: vec![node.clone()],
        emitters: vec![],
    };
    let mut out = bake_scene_script(&single_script, Some(res)).splats;
    if !fill_interior {
        return out;
    }

    let local_ext = node.shape.local_half_extents() * Vec3::from(node.scale).abs();
    let r = local_ext.length();
    let center = Vec3::from(node.pos);
    let bmin = center - Vec3::splat(r);
    let bmax = center + Vec3::splat(r);
    let step = (res * 1.15).max(0.06);
    let nx = (((bmax.x - bmin.x) / step).ceil() as usize).clamp(1, 64);
    let ny = (((bmax.y - bmin.y) / step).ceil() as usize).clamp(1, 64);
    let nz = (((bmax.z - bmin.z) / step).ceil() as usize).clamp(1, 64);

    let cov = covariance_from_basis(Vec3::X, Vec3::Z, Vec3::Y, step * 0.5, step * 0.5, step * 0.5);
    for iz in 0..=nz {
        let z = bmin.z + iz as f32 * step;
        for iy in 0..=ny {
            let y = bmin.y + iy as f32 * step;
            for ix in 0..=nx {
                let x = bmin.x + ix as f32 * step;
                let p = Vec3::new(x, y, z);
                let (loc, min_s) =
                    world_to_local(p, Vec3::from(node.pos), node.rot_deg, node.scale);
                let d = node.shape.distance(loc) * min_s;
                if d < -res * 0.55 {
                    // Hidden volumetric MPM particle: density = 0.0 so renderer culls it automatically!
                    out.push(SplatGpu::new(
                        p,
                        0.0,
                        cov,
                        node.color,
                        node.ramp_id,
                        node.kind_id,
                        node.footprint,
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
