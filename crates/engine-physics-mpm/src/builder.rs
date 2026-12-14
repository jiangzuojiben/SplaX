use bytemuck::{Pod, Zeroable};
use engine_terrain::TerrainComp;
use glam::{Mat4, Vec3};

pub const MAX_FORCE_FIELDS: usize = 8;
pub const MAX_COLLIDERS: usize = 16;
pub const MAX_FLUID_EMITTERS: usize = 4;
pub const MAX_FLUID_IMPULSES: usize = 8;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct FluidEmitterGpu {
    /// `xyz = waterfall lip center in world space`, `w = half_width`
    pub lip_center_hw: [f32; 4],
    /// `xyz = initial outflow velocity (m/s)`, `w = lip_thickness`
    pub outflow_vel_thick: [f32; 4],
    /// `x = recycle_y` (particles below this Y recycle to lip),
    /// `y = lip_right_x`, `z = lip_right_z`, `w = turbulent_spread`
    pub recycle_dir_jitter: [f32; 4],
    /// `x = start_particle`, `y = particle_count`, `z = enabled (0/1)`, `w = pad`
    pub range_enabled: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct FluidImpulseGpu {
    /// `xyz = world pos`, `w = radius` (`<= 0` inactive)
    pub pos_rad: [f32; 4],
    /// `xyz = velocity delta (m/s)`, `w = pad`
    pub vel_pad: [f32; 4],
}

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

/// Pure scene-agnostic SoA simulation payload consumed by `MpmSolver::upload_payload`.
/// Built upstream (e.g. `engine-runtime::mpm_builder`) so `engine-physics-mpm` stays
/// strictly L3 with ZERO dependency on `engine-ecs`, `engine-scene`, `engine-assets`, or `engine-anim`.
#[derive(Clone, Debug, Default)]
pub struct MpmSimPayload {
    pub terrain_field: Option<MpmTerrainField>,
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
    pub fluid_emitters: Vec<FluidEmitterGpu>,
    pub domain_min: [f32; 3],
    pub domain_size: f32,
    pub floor_y: f32,
}

impl MpmSimPayload {
    pub fn particle_count(&self) -> u32 {
        self.pos_mass.len() as u32
    }
}

/// Extract world-space `MpmTerrainField` textures from a `TerrainComp` and its `GlobalTransform`.
/// Supports arbitrary translation, scale, AND rotation (resampling over the rotated world XZ AABB
/// whenever `rot` is non-identity or XZ axes are reflected).
pub fn extract_mpm_terrain_field(tc: &TerrainComp, global: Mat4) -> MpmTerrainField {
    let grid = tc.grid_cow();
    let (m, inv, scale, rot, pos) = if global.is_finite() && global.determinant().abs() > 1e-6 {
        let (s, r, p) = global.to_scale_rotation_translation();
        (global, global.inverse(), s, r, p)
    } else {
        (
            Mat4::IDENTITY,
            Mat4::IDENTITY,
            Vec3::ONE,
            glam::Quat::IDENTITY,
            Vec3::ZERO,
        )
    };
    let is_rotated_or_flipped =
        rot.angle_between(glam::Quat::IDENTITY) > 1e-4 || scale.x < 0.0 || scale.z < 0.0;

    if is_rotated_or_flipped {
        let ox = grid.origin_x();
        let oz = grid.origin_z();
        let wx_span = grid.world_size_x();
        let wz_span = grid.world_size_z();
        let corners = [
            m.transform_point3(Vec3::new(ox, 0.0, oz)),
            m.transform_point3(Vec3::new(ox + wx_span, 0.0, oz)),
            m.transform_point3(Vec3::new(ox, 0.0, oz + wz_span)),
            m.transform_point3(Vec3::new(ox + wx_span, 0.0, oz + wz_span)),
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

        let inv_gx = size_x / (gx - 1) as f32;
        let inv_gz = size_z / (gz - 1) as f32;
        for iz in 0..gz {
            let wz = min_z + iz as f32 * inv_gz;
            for ix in 0..gx {
                let wx = min_x + ix as f32 * inv_gx;
                let (h_raw, n_raw, flow) =
                    TerrainComp::sample_world_surface_with_grid(&grid, m, inv, wx, wz);
                let h = if h_raw.is_finite() { h_raw } else { pos.y };
                min_y = min_y.min(h);
                max_y = max_y.max(h);
                let n = Vec3::from(n_raw).normalize_or_zero();
                let n = if n.is_finite() && n.length_squared() > 0.25 {
                    n
                } else {
                    Vec3::Y
                };
                height_normal_rgba.push([h, n.x, n.y, n.z]);
                flow_rgba.push([flow[0], flow[1], 0.0, 0.0]);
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

#[cfg(test)]
mod tests {
    use super::*;
    use engine_terrain::{TerrainComp, TerrainGenConfig};

    #[test]
    fn extract_mpm_terrain_field_rotates_heights_and_flow_into_world_space() {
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
        for iz in 0..17u32 {
            for ix in 0..17u32 {
                let x = -2.0 + ix as f32 * 0.25;
                let flat = iz * 17 + ix;
                tc.height_deltas.insert(flat, 0.5 * x);
                tc.flow_overrides.insert(flat, [2.0, 0.0]);
            }
        }
        tc.reset_runtime_state();

        let rot_y90 = Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let field = extract_mpm_terrain_field(&tc, rot_y90);
        let idx_neg_z = 2 * field.grid_x as usize + (field.grid_x as usize / 2);
        let idx_pos_z =
            (field.grid_z as usize - 3) * field.grid_x as usize + (field.grid_x as usize / 2);
        let h_neg_z = field.height_normal_rgba[idx_neg_z][0];
        let h_pos_z = field.height_normal_rgba[idx_pos_z][0];
        assert!(
            h_neg_z > h_pos_z + 0.5,
            "Rotated terrain field must rise along world -Z: h(-z)={h_neg_z:.3}, h(+z)={h_pos_z:.3}"
        );
        let mid_flow = field.flow_rgba
            [(field.grid_z as usize / 2) * field.grid_x as usize + (field.grid_x as usize / 2)];
        assert!(
            mid_flow[1] < -1.5 && mid_flow[0].abs() < 0.2,
            "Rotated local +X flow must point along world -Z, got {mid_flow:?}"
        );
    }
}
