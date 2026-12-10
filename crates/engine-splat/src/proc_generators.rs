//! Phase 3 Procedural Nature, Geological, Modular Architecture, and XPBD Cable/Cloth Generators.
//!
//! Inspired by Ink Studio's `K.grow`, `K.build`, and `K.xpbd` kernels, all four ECS components
//! are 100% deterministic, pure-Rust, WASM-safe, and bake directly into oriented `SplatGpu` surfels
//! with proper tangential covariance, normal packing, and optional `AnimMode::WindSway` sway.

use crate::types::{
    AnimMode, FootprintShape, SplatGpu, covariance_from_quat_scale, pack_kind_footprint_mat,
    pack_normal_anim, pack_rgb_ramp,
};
use glam::{Quat, Vec3};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

// ============================================================================
// Shared deterministic RNG & surfel emission helpers
// ============================================================================

#[derive(Clone, Copy)]
struct ProcRng(u32);

impl ProcRng {
    fn new(seed: u32) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9) ^ 0xA511_E9B3)
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = if x == 0 { 0x6D2B_79F5 } else { x };
        self.0
    }

    #[inline]
    fn f01(&mut self) -> f32 {
        (self.next_u32() & 0x00FF_FFFF) as f32 / 16_777_215.0
    }

    #[inline]
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f01()
    }
}

#[inline]
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).round().clamp(0.0, 255.0) as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).round().clamp(0.0, 255.0) as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).round().clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn shade_rgb(c: [u8; 3], factor: f32) -> [u8; 3] {
    [
        (c[0] as f32 * factor).round().clamp(0.0, 255.0) as u8,
        (c[1] as f32 * factor).round().clamp(0.0, 255.0) as u8,
        (c[2] as f32 * factor).round().clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn ortho_basis(n: Vec3) -> (Vec3, Vec3, Vec3) {
    let n = n.normalize_or(Vec3::Y);
    let up = if n.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
    let t1 = up.cross(n).normalize_or(Vec3::X);
    let t2 = n.cross(t1).normalize_or(Vec3::Z);
    (t1, t2, n)
}

#[inline]
fn push_surfel(
    out: &mut Vec<SplatGpu>,
    pos: Vec3,
    t1: Vec3,
    _t2: Vec3,
    normal: Vec3,
    scale_t1: f32,
    scale_t2: f32,
    scale_n: f32,
    color: [u8; 3],
    kind_id: u16,
    footprint: FootprintShape,
    mat_id: u16,
    anim_mode: AnimMode,
    anim_speed: f32,
    anim_range: f32,
    phase: f32,
) {
    if !pos.is_finite() {
        return;
    }
    let n = normal.normalize_or(Vec3::Y);
    let u = t1.normalize_or_zero();
    let (u, v) = if u.length_squared() > 0.25 {
        let v = n.cross(u).normalize_or_zero();
        let u = v.cross(n).normalize_or(Vec3::X);
        (u, v)
    } else {
        let (a, b, _) = ortho_basis(n);
        (a, b)
    };
    let basis = glam::Mat3::from_cols(u, v, n);
    let quat = Quat::from_mat3(&basis).normalize();
    let scale = Vec3::new(
        scale_t1.clamp(0.006, 2.5),
        scale_t2.clamp(0.006, 2.5),
        scale_n.clamp(0.004, 1.5),
    );
    let cov = covariance_from_quat_scale(quat, scale);
    out.push(SplatGpu {
        pos_density: [pos.x, pos.y, pos.z, 0.98],
        cov0_color: [cov[0], cov[1], cov[2], pack_rgb_ramp(color, 0)],
        cov1_kind: [
            cov[3],
            cov[4],
            cov[5],
            pack_kind_footprint_mat(kind_id, footprint, 0, mat_id),
        ],
        anim_extra: [
            phase,
            anim_speed,
            anim_range,
            pack_normal_anim(n, anim_mode),
        ],
    });
}

fn push_disc_surfel(
    out: &mut Vec<SplatGpu>,
    pos: Vec3,
    normal: Vec3,
    radius: f32,
    color: [u8; 3],
    kind_id: u16,
    footprint: FootprintShape,
    mat_id: u16,
    anim_mode: AnimMode,
    anim_speed: f32,
    anim_range: f32,
    phase: f32,
) {
    let (t1, t2, n) = ortho_basis(normal);
    push_surfel(
        out,
        pos,
        t1,
        t2,
        n,
        radius,
        radius,
        (radius * 0.30).max(0.005),
        color,
        kind_id,
        footprint,
        mat_id,
        anim_mode,
        anim_speed,
        anim_range,
        phase,
    );
}

fn emit_tapered_tube(
    out: &mut Vec<SplatGpu>,
    a: Vec3,
    b: Vec3,
    ra: f32,
    rb: f32,
    step: f32,
    color_a: [u8; 3],
    color_b: [u8; 3],
    kind_id: u16,
    rng: &mut ProcRng,
    anim_mode: AnimMode,
    anim_speed: f32,
    wind_a: f32,
    wind_b: f32,
) {
    let delta = b - a;
    let len = delta.length();
    if len < 1e-4 {
        return;
    }
    let dir = delta / len;
    let (u, v, _) = ortho_basis(dir);
    let rings = ((len / step).ceil() as usize).clamp(2, 96);
    for ri in 0..=rings {
        let t = ri as f32 / rings as f32;
        let center = a.lerp(b, t);
        let r = (ra + (rb - ra) * t).max(0.012);
        let circ = TAU * r;
        let segs = ((circ / (step * 1.15)).ceil() as usize).clamp(5, 28);
        let base_c = lerp_rgb(color_a, color_b, t);
        let wind = wind_a + (wind_b - wind_a) * t;
        let s_ring = (circ / segs as f32 * 0.72).clamp(0.012, 0.55);
        let s_len = (len / rings as f32 * 0.76).clamp(0.012, 0.55);
        for si in 0..segs {
            let ang = (si as f32 + (ri % 2) as f32 * 0.5) / segs as f32 * TAU;
            let n = (u * ang.cos() + v * ang.sin()).normalize_or(Vec3::X);
            let p = center + n * r;
            let furrow = 0.88 + 0.22 * rng.f01();
            push_surfel(
                out,
                p,
                dir,
                n.cross(dir),
                n,
                s_len,
                s_ring,
                (s_ring * 0.32).max(0.006),
                shade_rgb(base_c, furrow),
                kind_id,
                FootprintShape::HardDisc,
                0,
                anim_mode,
                anim_speed,
                wind,
                p.x * 0.7 + p.z * 0.9,
            );
        }
    }
}

fn emit_box_surface(
    out: &mut Vec<SplatGpu>,
    center: Vec3,
    half: Vec3,
    rot: Quat,
    step: f32,
    color: [u8; 3],
    kind_id: u16,
    rng: &mut ProcRng,
    color_jitter: f32,
    footprint: FootprintShape,
) {
    let step = step.clamp(0.025, 0.5);
    let axes = [
        (Vec3::X, Vec3::Y, Vec3::Z, half.x, half.y, half.z),
        (Vec3::NEG_X, Vec3::Y, Vec3::NEG_Z, half.x, half.y, half.z),
        (Vec3::Y, Vec3::X, Vec3::NEG_Z, half.y, half.x, half.z),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z, half.y, half.x, half.z),
        (Vec3::Z, Vec3::X, Vec3::Y, half.z, half.x, half.y),
        (Vec3::NEG_Z, Vec3::NEG_X, Vec3::Y, half.z, half.x, half.y),
    ];
    for (n_loc, u_loc, v_loc, hn, hu, hv) in axes {
        let nu = ((2.0 * hu / step).ceil() as usize).clamp(1, 64);
        let nv = ((2.0 * hv / step).ceil() as usize).clamp(1, 64);
        let du = (2.0 * hu) / nu as f32;
        let dv = (2.0 * hv) / nv as f32;
        let wn = rot * n_loc;
        let wu = rot * u_loc;
        let wv = rot * v_loc;
        for iu in 0..nu {
            let fu = -hu + (iu as f32 + 0.5) * du;
            for iv in 0..nv {
                let fv = -hv + (iv as f32 + 0.5) * dv;
                let p_loc = n_loc * hn + u_loc * fu + v_loc * fv;
                let wp = center + rot * p_loc;
                let j = 1.0 + (rng.f01() * 2.0 - 1.0) * color_jitter;
                push_surfel(
                    out,
                    wp,
                    wu,
                    wv,
                    wn,
                    du * 0.62,
                    dv * 0.62,
                    (du.min(dv) * 0.28).max(0.006),
                    shade_rgb(color, j),
                    kind_id,
                    footprint,
                    0,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
            }
        }
    }
}

fn value_noise3(p: Vec3, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let hash = |x: i32, y: i32, z: i32| -> f32 {
        let mut h = (x.wrapping_mul(374_761_393))
            .wrapping_add(y.wrapping_mul(668_265_263))
            .wrapping_add(z.wrapping_mul(2_147_483_647u32 as i32))
            .wrapping_add(seed as i32);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        ((h ^ (h >> 16)) as u32 & 0xFFFF) as f32 / 65535.0
    };
    let ix = i.x as i32;
    let iy = i.y as i32;
    let iz = i.z as i32;
    let n000 = hash(ix, iy, iz);
    let n100 = hash(ix + 1, iy, iz);
    let n010 = hash(ix, iy + 1, iz);
    let n110 = hash(ix + 1, iy + 1, iz);
    let n001 = hash(ix, iy, iz + 1);
    let n101 = hash(ix + 1, iy, iz + 1);
    let n011 = hash(ix, iy + 1, iz + 1);
    let n111 = hash(ix + 1, iy + 1, iz + 1);
    let nx00 = n000 + (n100 - n000) * u.x;
    let nx10 = n010 + (n110 - n010) * u.x;
    let nx01 = n001 + (n101 - n001) * u.x;
    let nx11 = n011 + (n111 - n011) * u.x;
    let nxy0 = nx00 + (nx10 - nx00) * u.y;
    let nxy1 = nx01 + (nx11 - nx01) * u.y;
    nxy0 + (nxy1 - nxy0) * u.z
}

fn fbm3(p: Vec3, seed: u32) -> f32 {
    0.55 * value_noise3(p, seed)
        + 0.30 * value_noise3(p * 2.07 + Vec3::splat(7.3), seed.wrapping_add(19))
        + 0.15 * value_noise3(p * 4.19 + Vec3::splat(13.1), seed.wrapping_add(47))
}

// ============================================================================
// 1. VegetationComp (Tree, Bush, GrassTuft, Fern, Flower, SurfaceVine / K.grow)
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum VegetationKind {
    Tree,
    Bush,
    GrassTuft,
    Fern,
    Flower,
    SurfaceVine,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum CanopyStyle {
    BillowCloud,
    ConiferTiers,
    WeepingWillow,
    PalmFronds,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct VegetationComp {
    pub kind: VegetationKind,
    pub canopy_style: CanopyStyle,
    pub seed: u32,
    pub height: f32,
    pub trunk_radius: f32,
    pub canopy_radius: f32,
    pub branch_levels: u8,
    pub branch_spread: f32,
    pub leaf_density: f32,
    pub bark_color: [u8; 3],
    pub leaf_color: [u8; 3],
    pub leaf_tip_color: [u8; 3],
    pub wind_weight: f32,
    pub splat_res: f32,
    /// Optional local anchor waypoints for `SurfaceVine` (`K.grow`). When empty, climbs a natural spiral.
    pub vine_anchors: Vec<[f32; 3]>,
}

impl Default for VegetationComp {
    fn default() -> Self {
        Self {
            kind: VegetationKind::Tree,
            canopy_style: CanopyStyle::BillowCloud,
            seed: 42,
            height: 3.4,
            trunk_radius: 0.22,
            canopy_radius: 1.45,
            branch_levels: 3,
            branch_spread: 0.62,
            leaf_density: 1.0,
            bark_color: [108, 76, 52],
            leaf_color: [66, 134, 58],
            leaf_tip_color: [148, 198, 78],
            wind_weight: 0.14,
            splat_res: 0.08,
            vine_anchors: Vec::new(),
        }
    }
}

fn emit_leaf_cloud(
    out: &mut Vec<SplatGpu>,
    center: Vec3,
    radii: Vec3,
    count: usize,
    leaf_color: [u8; 3],
    tip_color: [u8; 3],
    leaf_rad: f32,
    wind_weight: f32,
    kind_id: u16,
    rng: &mut ProcRng,
) {
    let n = count.clamp(12, 1600);
    let golden = PI * (3.0 - 5.0_f32.sqrt());
    for i in 0..n {
        let y = 1.0 - (i as f32 + 0.5) / n as f32 * 2.0;
        let r_xy = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * i as f32 + rng.range(-0.18, 0.18);
        let dir = Vec3::new(theta.cos() * r_xy, y, theta.sin() * r_xy);
        let puff = 0.84 + 0.26 * rng.f01();
        let p = center + dir * radii * puff;
        let nrm = (dir + Vec3::new(0.0, 0.28, 0.0)).normalize_or(Vec3::Y);
        let crown_t = ((dir.y * 0.5 + 0.5) * 0.75 + rng.f01() * 0.25).clamp(0.0, 1.0);
        let col = shade_rgb(lerp_rgb(leaf_color, tip_color, crown_t), 0.72 + 0.34 * crown_t);
        let (t1, t2, nn) = ortho_basis(nrm);
        let lr = leaf_rad * rng.range(0.78, 1.25);
        push_surfel(
            out,
            p,
            t1,
            t2,
            nn,
            lr,
            lr * rng.range(0.72, 1.1),
            (lr * 0.28).max(0.008),
            col,
            kind_id,
            FootprintShape::HardDisc,
            0,
            if wind_weight > 0.001 { AnimMode::WindSway } else { AnimMode::Static },
            1.6 + rng.f01() * 0.7,
            wind_weight * (0.45 + 0.55 * crown_t),
            p.x * 0.9 + p.z * 1.1 + p.y * 0.4,
        );
    }
}

/// Bake a `VegetationComp` into oriented foliage & bark `SplatGpu` surfels.
pub fn bake_vegetation(comp: &VegetationComp, kind_id: u16) -> Vec<SplatGpu> {
    let mut out = Vec::new();
    let mut rng = ProcRng::new(comp.seed ^ 0x517C_C1B7);
    let step = comp.splat_res.clamp(0.03, 0.35);
    let h = comp.height.clamp(0.25, 24.0);
    let tr = comp.trunk_radius.clamp(0.02, 2.5);
    let cr = comp.canopy_radius.clamp(0.15, 12.0);
    let density = comp.leaf_density.clamp(0.2, 3.0);
    let wind = comp.wind_weight.clamp(0.0, 1.0);
    let bark_dark = shade_rgb(comp.bark_color, 0.76);

    match comp.kind {
        VegetationKind::Tree => {
            match comp.canopy_style {
                CanopyStyle::PalmFronds => {
                    // Gently curving ringed palm trunk
                    let segs = 10usize;
                    let lean = Vec3::new(rng.range(-0.28, 0.28), 0.0, rng.range(-0.28, 0.28)) * h;
                    let mut prev = Vec3::ZERO;
                    for i in 1..=segs {
                        let t = i as f32 / segs as f32;
                        let p = Vec3::new(0.0, h * t, 0.0) + lean * (t * t);
                        let r0 = tr * (1.0 - 0.42 * ((i - 1) as f32 / segs as f32));
                        let r1 = tr * (1.0 - 0.42 * t);
                        emit_tapered_tube(
                            &mut out,
                            prev,
                            p,
                            r0,
                            r1,
                            step,
                            if i % 2 == 0 { comp.bark_color } else { bark_dark },
                            comp.bark_color,
                            kind_id,
                            &mut rng,
                            AnimMode::Static,
                            0.0,
                            0.0,
                            0.0,
                        );
                        prev = p;
                    }
                    // Radiating arched feather fronds
                    let frond_count = (8.0 * density.sqrt()).round().clamp(6.0, 14.0) as usize;
                    let frond_len = cr * 1.35;
                    for fi in 0..frond_count {
                        let ang = fi as f32 / frond_count as f32 * TAU + rng.range(-0.15, 0.15);
                        let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
                        let side = Vec3::new(-ang.sin(), 0.0, ang.cos());
                        let lift = rng.range(0.25, 0.65);
                        let steps = ((frond_len / (step * 1.1)).ceil() as usize).clamp(8, 28);
                        for si in 1..=steps {
                            let t = si as f32 / steps as f32;
                            let arch_y = lift * frond_len * t - 0.65 * frond_len * t * t;
                            let spine = prev + dir * (frond_len * t) + Vec3::Y * arch_y;
                            let col = lerp_rgb(comp.leaf_color, comp.leaf_tip_color, t);
                            let blade_w = (1.0 - (t - 0.35).abs() * 1.25).clamp(0.18, 1.0) * (cr * 0.30);
                            for sgn in [-1.0_f32, 1.0] {
                                let lp = spine + side * (sgn * blade_w * 0.55) - Vec3::Y * (blade_w * 0.18);
                                let n = (Vec3::Y + side * (sgn * 0.35) + dir * 0.15).normalize_or(Vec3::Y);
                                push_surfel(
                                    &mut out,
                                    lp,
                                    side * sgn,
                                    dir,
                                    n,
                                    blade_w * 0.62,
                                    step * 0.85,
                                    step * 0.25,
                                    col,
                                    kind_id,
                                    FootprintShape::HardDisc,
                                    0,
                                    if wind > 0.001 { AnimMode::WindSway } else { AnimMode::Static },
                                    1.8,
                                    wind * t,
                                    fi as f32 + t * 2.0,
                                );
                            }
                        }
                    }
                }
                CanopyStyle::ConiferTiers => {
                    // Straight tapered pine trunk
                    emit_tapered_tube(
                        &mut out,
                        Vec3::ZERO,
                        Vec3::new(0.0, h * 0.92, 0.0),
                        tr,
                        tr * 0.15,
                        step,
                        bark_dark,
                        comp.bark_color,
                        kind_id,
                        &mut rng,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    );
                    let tiers = (5 + comp.branch_levels as usize).clamp(4, 10);
                    let start_y = h * 0.22;
                    for ti in 0..tiers {
                        let frac = ti as f32 / (tiers.saturating_sub(1).max(1)) as f32;
                        let ty = start_y + (h - start_y) * frac;
                        let r_tier = cr * (1.0 - frac * 0.82).max(0.16);
                        let boughs = ((7.0 * (1.0 - frac * 0.4)).round() as usize).max(4);
                        for bi in 0..boughs {
                            let ang = bi as f32 / boughs as f32 * TAU + ti as f32 * 0.618;
                            let dir = Vec3::new(ang.cos(), -0.26, ang.sin()).normalize();
                            let tip = Vec3::new(0.0, ty, 0.0) + dir * r_tier;
                            let count = ((28.0 * density * (1.0 - frac * 0.55)) as usize).clamp(12, 90);
                            emit_leaf_cloud(
                                &mut out,
                                Vec3::new(0.0, ty, 0.0).lerp(tip, 0.62),
                                Vec3::new(r_tier * 0.42, r_tier * 0.24, r_tier * 0.42),
                                count,
                                comp.leaf_color,
                                comp.leaf_tip_color,
                                step * 1.15,
                                wind * (0.4 + 0.6 * frac),
                                kind_id,
                                &mut rng,
                            );
                        }
                    }
                    // Spire crown tip
                    emit_leaf_cloud(
                        &mut out,
                        Vec3::new(0.0, h * 0.98, 0.0),
                        Vec3::new(cr * 0.18, h * 0.12, cr * 0.18),
                        (24.0 * density) as usize,
                        comp.leaf_color,
                        comp.leaf_tip_color,
                        step * 1.0,
                        wind,
                        kind_id,
                        &mut rng,
                    );
                }
                CanopyStyle::BillowCloud | CanopyStyle::WeepingWillow => {
                    // Buttress roots
                    for ri in 0..4 {
                        let ang = ri as f32 * PI * 0.5 + rng.range(-0.25, 0.25);
                        let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
                        emit_tapered_tube(
                            &mut out,
                            Vec3::new(0.0, h * 0.12, 0.0),
                            dir * (tr * 2.2),
                            tr * 0.62,
                            tr * 0.18,
                            step,
                            bark_dark,
                            bark_dark,
                            kind_id,
                            &mut rng,
                            AnimMode::Static,
                            0.0,
                            0.0,
                            0.0,
                        );
                    }
                    // Recursive L-system branching
                    struct BranchJob {
                        start: Vec3,
                        dir: Vec3,
                        len: f32,
                        radius: f32,
                        depth: u8,
                    }
                    let max_depth = comp.branch_levels.clamp(1, 4);
                    let mut stack = vec![BranchJob {
                        start: Vec3::ZERO,
                        dir: Vec3::new(rng.range(-0.06, 0.06), 1.0, rng.range(-0.06, 0.06)).normalize(),
                        len: h * 0.46,
                        radius: tr,
                        depth: 0,
                    }];
                    let mut canopy_tips = Vec::new();
                    while let Some(job) = stack.pop() {
                        let end = job.start + job.dir * job.len;
                        let r_end = (job.radius * 0.66).max(0.02);
                        emit_tapered_tube(
                            &mut out,
                            job.start,
                            end,
                            job.radius,
                            r_end,
                            step,
                            bark_dark,
                            comp.bark_color,
                            kind_id,
                            &mut rng,
                            AnimMode::Static,
                            0.0,
                            0.0,
                            0.0,
                        );
                        if job.depth + 1 >= max_depth {
                            canopy_tips.push(end);
                        } else {
                            let children = if job.depth == 0 { 4 } else { 3 };
                            let (u, v, _) = ortho_basis(job.dir);
                            for ci in 0..children {
                                let az = ci as f32 / children as f32 * TAU + rng.range(-0.35, 0.35);
                                let spread = comp.branch_spread.clamp(0.25, 1.15) * rng.range(0.75, 1.18);
                                let child_dir = (job.dir
                                    + (u * az.cos() + v * az.sin()) * spread
                                    + Vec3::Y * 0.25)
                                    .normalize();
                                stack.push(BranchJob {
                                    start: job.start.lerp(end, rng.range(0.72, 1.0)),
                                    dir: child_dir,
                                    len: job.len * rng.range(0.64, 0.80),
                                    radius: r_end,
                                    depth: job.depth + 1,
                                });
                            }
                        }
                    }
                    if canopy_tips.is_empty() {
                        canopy_tips.push(Vec3::new(0.0, h * 0.72, 0.0));
                    }
                    let per_lobe = ((120.0 * density) / (canopy_tips.len() as f32).sqrt()).clamp(28.0, 220.0) as usize;
                    for tip in &canopy_tips {
                        let rad = cr * rng.range(0.42, 0.62);
                        emit_leaf_cloud(
                            &mut out,
                            *tip + Vec3::new(0.0, rad * 0.22, 0.0),
                            Vec3::new(rad, rad * 0.72, rad),
                            per_lobe,
                            comp.leaf_color,
                            comp.leaf_tip_color,
                            step * 1.35,
                            wind,
                            kind_id,
                            &mut rng,
                        );
                        if comp.canopy_style == CanopyStyle::WeepingWillow {
                            // Dangling willow vine strands
                            for si in 0..5 {
                                let a = si as f32 / 5.0 * TAU + rng.f01();
                                let anchor = *tip + Vec3::new(a.cos() * rad * 0.78, 0.0, a.sin() * rad * 0.78);
                                let strand_len = h * rng.range(0.32, 0.54);
                                let steps = ((strand_len / (step * 1.1)).ceil() as usize).clamp(5, 22);
                                for k in 0..=steps {
                                    let t = k as f32 / steps as f32;
                                    let p = anchor + Vec3::new(0.0, -strand_len * t, 0.0);
                                    let col = lerp_rgb(comp.leaf_color, comp.leaf_tip_color, t);
                                    push_disc_surfel(
                                        &mut out,
                                        p,
                                        Vec3::new(a.cos(), 0.2, a.sin()).normalize(),
                                        step * 0.95,
                                        col,
                                        kind_id,
                                        FootprintShape::HardDisc,
                                        0,
                                        if wind > 0.001 { AnimMode::WindSway } else { AnimMode::Static },
                                        2.1,
                                        wind * (0.3 + 0.9 * t),
                                        p.x + p.z + t * 1.7,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
        VegetationKind::Bush => {
            let lobes = 5usize;
            for li in 0..lobes {
                let ang = li as f32 / lobes as f32 * TAU + rng.range(-0.3, 0.3);
                let offset = if li == 0 {
                    Vec3::new(0.0, h * 0.45, 0.0)
                } else {
                    Vec3::new(ang.cos() * cr * 0.45, h * rng.range(0.28, 0.42), ang.sin() * cr * 0.45)
                };
                let r = cr * if li == 0 { 0.65 } else { 0.48 };
                emit_leaf_cloud(
                    &mut out,
                    offset,
                    Vec3::new(r, r * 0.76, r),
                    ((95.0 * density) as usize).clamp(32, 320),
                    comp.leaf_color,
                    comp.leaf_tip_color,
                    step * 1.15,
                    wind,
                    kind_id,
                    &mut rng,
                );
            }
        }
        VegetationKind::GrassTuft => {
            let blades = ((22.0 * density) as usize).clamp(8, 72);
            for bi in 0..blades {
                let ang = bi as f32 / blades as f32 * TAU + rng.range(-0.25, 0.25);
                let r_off = cr * 0.45 * rng.f01().sqrt();
                let base = Vec3::new(ang.cos() * r_off, 0.0, ang.sin() * r_off);
                let out_dir = Vec3::new(ang.cos(), 0.0, ang.sin());
                let side = Vec3::new(-ang.sin(), 0.0, ang.cos());
                let bh = h * rng.range(0.55, 1.15);
                let droop = cr * rng.range(0.25, 0.65);
                let segs = ((bh / (step * 1.1)).ceil() as usize).clamp(4, 14);
                for si in 0..=segs {
                    let t = si as f32 / segs as f32;
                    let p = base + out_dir * (droop * t * t) + Vec3::Y * (bh * t * (1.0 - 0.15 * t));
                    let tang = (out_dir * (2.0 * droop * t) + Vec3::Y * bh).normalize_or(Vec3::Y);
                    let n = side.cross(tang).normalize_or(out_dir);
                    let col = lerp_rgb(comp.leaf_color, comp.leaf_tip_color, t);
                    push_surfel(
                        &mut out,
                        p,
                        tang,
                        side,
                        n,
                        (bh / segs as f32 * 0.75).max(0.015),
                        step * (1.0 - 0.65 * t).max(0.25),
                        step * 0.22,
                        col,
                        kind_id,
                        FootprintShape::HardDisc,
                        0,
                        if wind > 0.001 { AnimMode::WindSway } else { AnimMode::Static },
                        2.4,
                        wind * t * t,
                        base.x * 3.1 + base.z * 2.7,
                    );
                }
            }
        }
        VegetationKind::Fern => {
            let fronds = ((9.0 * density) as usize).clamp(5, 16);
            for fi in 0..fronds {
                let ang = fi as f32 / fronds as f32 * TAU + rng.range(-0.18, 0.18);
                let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
                let side = Vec3::new(-ang.sin(), 0.0, ang.cos());
                let len = cr * rng.range(0.8, 1.25);
                let segs = ((len / (step * 0.9)).ceil() as usize).clamp(6, 20);
                for si in 1..=segs {
                    let t = si as f32 / segs as f32;
                    let arch = h * (t * 0.9 - 0.55 * t * t);
                    let spine = dir * (len * t) + Vec3::Y * arch.max(0.02);
                    let pinna_w = (1.0 - (t - 0.3).abs() * 1.2).clamp(0.15, 1.0) * (cr * 0.26);
                    let col = lerp_rgb(comp.leaf_color, comp.leaf_tip_color, t);
                    for sgn in [-1.0_f32, 1.0] {
                        let p = spine + side * (sgn * pinna_w * 0.55);
                        push_surfel(
                            &mut out,
                            p,
                            side * sgn,
                            dir,
                            (Vec3::Y + dir * 0.2).normalize(),
                            pinna_w * 0.62,
                            step * 0.65,
                            step * 0.2,
                            col,
                            kind_id,
                            FootprintShape::HardDisc,
                            0,
                            if wind > 0.001 { AnimMode::WindSway } else { AnimMode::Static },
                            2.0,
                            wind * t,
                            fi as f32 + t,
                        );
                    }
                }
            }
        }
        VegetationKind::Flower => {
            // Stem
            let top = Vec3::new(rng.range(-0.08, 0.08) * h, h, rng.range(-0.08, 0.08) * h);
            emit_tapered_tube(
                &mut out,
                Vec3::ZERO,
                top,
                (tr * 0.25).clamp(0.015, 0.08),
                (tr * 0.15).clamp(0.012, 0.06),
                step * 0.75,
                comp.leaf_color,
                comp.leaf_color,
                kind_id,
                &mut rng,
                if wind > 0.001 { AnimMode::WindSway } else { AnimMode::Static },
                1.8,
                0.0,
                wind * 0.6,
            );
            // Petals around center
            let petals = 8usize;
            let pr = (cr * 0.42).clamp(0.12, 0.9);
            for pi in 0..petals {
                let ang = pi as f32 / petals as f32 * TAU;
                let dir = Vec3::new(ang.cos(), 0.28, ang.sin()).normalize();
                let p = top + dir * (pr * 0.55);
                let side = Vec3::new(-ang.sin(), 0.0, ang.cos());
                push_surfel(
                    &mut out,
                    p,
                    dir,
                    side,
                    (Vec3::Y + dir * 0.35).normalize(),
                    pr * 0.52,
                    pr * 0.32,
                    step * 0.22,
                    comp.leaf_tip_color,
                    kind_id,
                    FootprintShape::HardDisc,
                    0,
                    if wind > 0.001 { AnimMode::WindSway } else { AnimMode::Static },
                    1.8,
                    wind,
                    pi as f32,
                );
            }
            // Golden center disc
            push_disc_surfel(
                &mut out,
                top + Vec3::Y * 0.03,
                Vec3::Y,
                pr * 0.28,
                [245, 204, 66],
                kind_id,
                FootprintShape::HardDisc,
                0,
                if wind > 0.001 { AnimMode::WindSway } else { AnimMode::Static },
                1.8,
                wind * 0.7,
                0.0,
            );
        }
        VegetationKind::SurfaceVine => {
            // K.grow creeping tendrils along either authored vine_anchors or a climbing spiral surface
            let anchors: Vec<Vec3> = if comp.vine_anchors.len() >= 2 {
                comp.vine_anchors.iter().map(|&a| Vec3::from_array(a)).collect()
            } else {
                let pts = 18usize;
                (0..=pts)
                    .map(|i| {
                        let t = i as f32 / pts as f32;
                        let a = t * TAU * 1.45 + rng.range(-0.15, 0.15);
                        Vec3::new(
                            a.cos() * cr * 0.45,
                            t * h,
                            a.sin() * cr * 0.45,
                        )
                    })
                    .collect()
            };
            let vine_r = (tr * 0.30).clamp(0.018, 0.12);
            for seg in anchors.windows(2) {
                let a = seg[0];
                let b = seg[1];
                emit_tapered_tube(
                    &mut out,
                    a,
                    b,
                    vine_r,
                    vine_r * 0.92,
                    step * 0.85,
                    comp.bark_color,
                    comp.leaf_color,
                    kind_id,
                    &mut rng,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
                let dir = (b - a).normalize_or(Vec3::Y);
                let (u, v, _) = ortho_basis(dir);
                let leaf_pairs = ((a.distance(b) / (step * 2.2) * density).ceil() as usize).clamp(1, 8);
                for li in 0..leaf_pairs {
                    let t = (li as f32 + 0.5) / leaf_pairs as f32;
                    let p = a.lerp(b, t);
                    let ang = rng.range(0.0, TAU);
                    let out_n = (u * ang.cos() + v * ang.sin()).normalize_or(Vec3::X);
                    let lp = p + out_n * (vine_r + step * 0.9);
                    let col = lerp_rgb(comp.leaf_color, comp.leaf_tip_color, rng.f01());
                    push_surfel(
                        &mut out,
                        lp,
                        out_n,
                        dir,
                        (out_n + Vec3::Y * 0.4).normalize(),
                        step * 1.35,
                        step * 0.95,
                        step * 0.25,
                        col,
                        kind_id,
                        FootprintShape::HardDisc,
                        0,
                        if wind > 0.001 { AnimMode::WindSway } else { AnimMode::Static },
                        2.0,
                        wind * 0.8,
                        lp.x + lp.y + lp.z,
                    );
                }
            }
        }
    }

    out
}

// ============================================================================
// 2. GeoFormComp (LayeredRock, Boulder, BasaltColumns, Stalactite, Icicle, CrystalCluster, SnowDrift, Frost)
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum GeoFormKind {
    LayeredRock,
    Boulder,
    BasaltColumns,
    Stalactite,
    Icicle,
    CrystalCluster,
    SnowDrift,
    Frost,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct GeoFormComp {
    pub kind: GeoFormKind,
    pub seed: u32,
    pub size: [f32; 3],
    pub strata_count: u8,
    pub detail_noise: f32,
    pub facet_sharpness: f32,
    pub primary_color: [u8; 3],
    pub secondary_color: [u8; 3],
    /// Snow/moss accumulation coverage on upward-facing surfaces (`0.0..=1.0`).
    pub snow_cap: f32,
    pub splat_res: f32,
}

impl Default for GeoFormComp {
    fn default() -> Self {
        Self {
            kind: GeoFormKind::LayeredRock,
            seed: 108,
            size: [1.6, 1.2, 1.4],
            strata_count: 5,
            detail_noise: 0.32,
            facet_sharpness: 0.65,
            primary_color: [122, 116, 108],
            secondary_color: [172, 158, 138],
            snow_cap: 0.0,
            splat_res: 0.07,
        }
    }
}

fn emit_hex_prism(
    out: &mut Vec<SplatGpu>,
    base: Vec3,
    rot: Quat,
    radius: f32,
    height: f32,
    tip_height: f32,
    step: f32,
    base_col: [u8; 3],
    tip_col: [u8; 3],
    kind_id: u16,
    rng: &mut ProcRng,
) {
    let sides = 6usize;
    let body_h = height.max(0.05);
    let r = radius.max(0.03);
    let rings = ((body_h / step).ceil() as usize).clamp(2, 48);
    let side_len = r;
    let side_steps = ((side_len / step).ceil() as usize).clamp(1, 16);

    for si in 0..sides {
        let a0 = si as f32 / sides as f32 * TAU;
        let a1 = (si + 1) as f32 / sides as f32 * TAU;
        let p0 = Vec3::new(a0.cos() * r, 0.0, a0.sin() * r);
        let p1 = Vec3::new(a1.cos() * r, 0.0, a1.sin() * r);
        let edge_u = (p1 - p0).normalize_or(Vec3::X);
        let n_loc = Vec3::new(((a0 + a1) * 0.5).cos(), 0.0, ((a0 + a1) * 0.5).sin()).normalize();
        let face_shade = 0.86 + 0.20 * ((si % 3) as f32 / 2.0);
        for ri in 0..rings {
            let fy = (ri as f32 + 0.5) / rings as f32;
            let col = shade_rgb(lerp_rgb(base_col, tip_col, fy * 0.7), face_shade);
            for ki in 0..side_steps {
                let fk = (ki as f32 + 0.5) / side_steps as f32;
                let loc = p0.lerp(p1, fk) + Vec3::Y * (fy * body_h);
                push_surfel(
                    out,
                    base + rot * loc,
                    rot * edge_u,
                    rot * Vec3::Y,
                    rot * n_loc,
                    (side_len / side_steps as f32 * 0.65).max(0.012),
                    (body_h / rings as f32 * 0.65).max(0.012),
                    step * 0.25,
                    col,
                    kind_id,
                    FootprintShape::Square,
                    0,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
            }
        }
        // Top cap or pyramidal crystal tip
        if tip_height > 0.01 {
            let apex = Vec3::new(0.0, body_h + tip_height, 0.0);
            let t0 = p0 + Vec3::Y * body_h;
            let t1 = p1 + Vec3::Y * body_h;
            let tri_n = (t1 - t0).cross(apex - t0).normalize_or(Vec3::Y);
            let tri_steps = ((tip_height / step).ceil() as usize).clamp(2, 14);
            for ri in 0..tri_steps {
                let v = (ri as f32 + 0.5) / tri_steps as f32;
                let row_n = (((1.0 - v) * side_steps as f32).ceil() as usize).max(1);
                for ki in 0..row_n {
                    let u = (ki as f32 + 0.5) / row_n as f32;
                    let base_edge = t0.lerp(t1, u);
                    let loc = base_edge.lerp(apex, v);
                    push_disc_surfel(
                        out,
                        base + rot * loc,
                        rot * tri_n,
                        step * 0.72,
                        shade_rgb(tip_col, 0.95 + 0.12 * v),
                        kind_id,
                        FootprintShape::Square,
                        0,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    );
                }
            }
        } else {
            // Flat hex cap wedge
            let cap_center = Vec3::new(0.0, body_h, 0.0);
            let t0 = p0 + Vec3::Y * body_h;
            let t1 = p1 + Vec3::Y * body_h;
            let cap_rings = ((r / step).ceil() as usize).clamp(1, 10);
            for ri in 0..cap_rings {
                let v = (ri as f32 + 0.5) / cap_rings as f32;
                let row_n = ((v * side_steps as f32).ceil() as usize).max(1);
                for ki in 0..row_n {
                    let u = (ki as f32 + 0.5) / row_n as f32;
                    let edge_p = t0.lerp(t1, u);
                    let loc = cap_center.lerp(edge_p, v);
                    push_disc_surfel(
                        out,
                        base + rot * loc,
                        rot * Vec3::Y,
                        step * 0.70,
                        shade_rgb(tip_col, 0.96 + 0.08 * rng.f01()),
                        kind_id,
                        FootprintShape::Square,
                        0,
                        AnimMode::Static,
                        0.0,
                        0.0,
                        0.0,
                    );
                }
            }
        }
    }
}

/// Bake a `GeoFormComp` into oriented geological/ice/crystal `SplatGpu` surfels.
pub fn bake_geo_form(comp: &GeoFormComp, kind_id: u16) -> Vec<SplatGpu> {
    let mut out = Vec::new();
    let mut rng = ProcRng::new(comp.seed ^ 0x243F_6A88);
    let step = comp.splat_res.clamp(0.03, 0.35);
    let sx = comp.size[0].clamp(0.2, 20.0);
    let sy = comp.size[1].clamp(0.15, 20.0);
    let sz = comp.size[2].clamp(0.2, 20.0);
    let noise_amp = comp.detail_noise.clamp(0.0, 1.0);
    let strata = comp.strata_count.clamp(1, 16) as f32;

    match comp.kind {
        GeoFormKind::LayeredRock | GeoFormKind::Boulder | GeoFormKind::SnowDrift | GeoFormKind::Frost => {
            let is_snow = matches!(comp.kind, GeoFormKind::SnowDrift | GeoFormKind::Frost);
            let area_est = 4.0 * PI * ((sx * sy + sy * sz + sz * sx) / 3.0) * 0.25;
            let count = ((area_est / (step * step * 0.72)) as usize).clamp(160, 4800);
            let golden = PI * (3.0 - 5.0_f32.sqrt());
            let rad = Vec3::new(sx * 0.5, sy * 0.5, sz * 0.5);
            for i in 0..count {
                let y_raw = 1.0 - (i as f32 + 0.5) / count as f32 * 2.0;
                // SnowDrift / Frost sit flat on ground (hemispherical pillow)
                let y = if is_snow { y_raw.abs() } else { y_raw };
                let r_xy = (1.0 - y * y).max(0.0).sqrt();
                let theta = golden * i as f32;
                let dir = Vec3::new(theta.cos() * r_xy, y, theta.sin() * r_xy).normalize_or(Vec3::Y);
                let nval = fbm3(dir * 2.4 + Vec3::splat(3.1), comp.seed);
                let strata_step = if comp.kind == GeoFormKind::LayeredRock {
                    let s = ((dir.y * 0.5 + 0.5) * strata).fract();
                    0.92 + 0.14 * (s * PI).sin()
                } else {
                    1.0
                };
                let disp = (1.0 + (nval - 0.5) * 2.0 * noise_amp) * strata_step;
                let mut p = dir * rad * disp;
                if is_snow {
                    // Wind-sculpted asymmetric drift
                    p.x += (1.0 - y) * sx * 0.18;
                    if comp.kind == GeoFormKind::Frost {
                        p.y *= 0.28;
                    }
                } else {
                    p.y += rad.y * 0.75;
                }
                // Approximate displaced normal + facet quantization
                let mut nrm = (dir / rad.max(Vec3::splat(0.05))).normalize_or(Vec3::Y);
                if comp.facet_sharpness > 0.05 && !is_snow {
                    let q = (4.0 + (1.0 - comp.facet_sharpness) * 10.0).max(3.0);
                    nrm = Vec3::new(
                        (nrm.x * q).round() / q,
                        (nrm.y * q).round() / q,
                        (nrm.z * q).round() / q,
                    )
                    .normalize_or(nrm);
                }
                let band_t = if comp.kind == GeoFormKind::LayeredRock {
                    ((dir.y * strata * 0.5 + 0.5 + nval * 0.25).fract() * 2.0 - 1.0).abs()
                } else {
                    nval
                };
                let mut col = lerp_rgb(comp.primary_color, comp.secondary_color, band_t);
                if is_snow {
                    col = lerp_rgb([218, 232, 248], [248, 252, 255], (nrm.y * 0.6 + 0.4).clamp(0.0, 1.0));
                } else if comp.snow_cap > 0.01 && nrm.y > (1.0 - comp.snow_cap * 0.85) {
                    col = [238, 244, 252];
                }
                push_disc_surfel(
                    &mut out,
                    p,
                    nrm,
                    step * 0.92,
                    col,
                    kind_id,
                    if is_snow { FootprintShape::HardDisc } else { FootprintShape::Square },
                    0,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
            }
        }
        GeoFormKind::BasaltColumns => {
            let col_r = (sx.min(sz) * 0.18).clamp(0.08, 0.8);
            let grid_r = 2i32;
            for gx in -grid_r..=grid_r {
                for gz in -grid_r..=grid_r {
                    let fx = gx as f32 * col_r * 1.74 + if gz & 1 != 0 { col_r * 0.87 } else { 0.0 };
                    let fz = gz as f32 * col_r * 1.52;
                    let dist = (fx * fx + fz * fz).sqrt();
                    let max_r = sx.max(sz) * 0.55;
                    if dist > max_r {
                        continue;
                    }
                    let falloff = (1.0 - (dist / max_r).powi(2)).max(0.2);
                    let col_h = sy * falloff * rng.range(0.55, 1.08);
                    emit_hex_prism(
                        &mut out,
                        Vec3::new(fx, 0.0, fz),
                        Quat::IDENTITY,
                        col_r * 0.96,
                        col_h,
                        0.0,
                        step,
                        comp.primary_color,
                        comp.secondary_color,
                        kind_id,
                        &mut rng,
                    );
                }
            }
        }
        GeoFormKind::Stalactite | GeoFormKind::Icicle => {
            let is_ice = comp.kind == GeoFormKind::Icicle;
            let spikes = (comp.strata_count as usize).clamp(3, 11);
            for si in 0..spikes {
                let frac = si as f32 / spikes as f32;
                let a = frac * TAU + rng.range(-0.3, 0.3);
                let off_r = if si == 0 { 0.0 } else { sx.min(sz) * rng.range(0.18, 0.45) };
                let base = Vec3::new(a.cos() * off_r, 0.0, a.sin() * off_r);
                let len = sy * if si == 0 { 1.0 } else { rng.range(0.42, 0.85) };
                let top_r = (sx.min(sz) * if si == 0 { 0.20 } else { 0.11 }).clamp(0.03, 0.5);
                let c_top = if is_ice { [186, 224, 250] } else { comp.primary_color };
                let c_tip = if is_ice { [238, 248, 255] } else { comp.secondary_color };
                emit_tapered_tube(
                    &mut out,
                    base,
                    base - Vec3::Y * len,
                    top_r,
                    0.012,
                    step * 0.85,
                    c_top,
                    c_tip,
                    kind_id,
                    &mut rng,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
            }
        }
        GeoFormKind::CrystalCluster => {
            let shards = (comp.strata_count as usize + 3).clamp(5, 13);
            for si in 0..shards {
                let frac = si as f32 / shards as f32;
                let yaw = frac * TAU + rng.range(-0.25, 0.25);
                let tilt = if si == 0 {
                    rng.range(0.0, 0.14)
                } else {
                    rng.range(0.22, 0.72)
                };
                let rot = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(tilt);
                let r = (sx.min(sz) * if si == 0 { 0.18 } else { rng.range(0.09, 0.15) }).clamp(0.04, 0.45);
                let h = sy * if si == 0 { 0.92 } else { rng.range(0.42, 0.82) };
                let offset = if si == 0 {
                    Vec3::ZERO
                } else {
                    Vec3::new(yaw.cos() * r * 1.1, 0.0, yaw.sin() * r * 1.1)
                };
                emit_hex_prism(
                    &mut out,
                    offset,
                    rot,
                    r,
                    h * 0.76,
                    h * 0.28,
                    step,
                    comp.primary_color,
                    comp.secondary_color,
                    kind_id,
                    &mut rng,
                );
            }
        }
    }

    out
}

// ============================================================================
// 3. ArchBuildComp (K.build Modular Socketed Architecture)
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum ArchKind {
    Stairs,
    Arch,
    Pillar,
    Fence,
    Roof,
    PipeRun,
    Wall,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct ArchSocket {
    pub name: String,
    pub local_pos: [f32; 3],
    pub local_dir: [f32; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct ArchBuildComp {
    pub kind: ArchKind,
    pub width: f32,
    pub height: f32,
    pub depth: f32,
    pub segments: u16,
    pub thickness: f32,
    pub relief_depth: f32,
    pub primary_color: [u8; 3],
    pub trim_color: [u8; 3],
    pub seed: u32,
    pub splat_res: f32,
}

impl Default for ArchBuildComp {
    fn default() -> Self {
        Self {
            kind: ArchKind::Arch,
            width: 2.6,
            height: 3.0,
            depth: 0.65,
            segments: 10,
            thickness: 0.42,
            relief_depth: 0.05,
            primary_color: [194, 178, 154],
            trim_color: [148, 134, 118],
            seed: 7,
            splat_res: 0.07,
        }
    }
}

impl ArchBuildComp {
    /// Compute modular `K.build` socket snap points for joining walls, arches, stairs, roofs, and pipes.
    pub fn compute_sockets(&self) -> Vec<ArchSocket> {
        let w = self.width.clamp(0.2, 30.0);
        let h = self.height.clamp(0.2, 30.0);
        let d = self.depth.clamp(0.1, 30.0);
        match self.kind {
            ArchKind::Stairs => vec![
                ArchSocket { name: "bottom".into(), local_pos: [0.0, 0.0, d * 0.5], local_dir: [0.0, 0.0, 1.0] },
                ArchSocket { name: "top".into(), local_pos: [0.0, h, -d * 0.5], local_dir: [0.0, 0.0, -1.0] },
            ],
            ArchKind::Arch | ArchKind::Wall | ArchKind::Fence => vec![
                ArchSocket { name: "left".into(), local_pos: [-w * 0.5, 0.0, 0.0], local_dir: [-1.0, 0.0, 0.0] },
                ArchSocket { name: "right".into(), local_pos: [w * 0.5, 0.0, 0.0], local_dir: [1.0, 0.0, 0.0] },
                ArchSocket { name: "top".into(), local_pos: [0.0, h, 0.0], local_dir: [0.0, 1.0, 0.0] },
            ],
            ArchKind::Pillar => vec![
                ArchSocket { name: "base".into(), local_pos: [0.0, 0.0, 0.0], local_dir: [0.0, -1.0, 0.0] },
                ArchSocket { name: "capital".into(), local_pos: [0.0, h, 0.0], local_dir: [0.0, 1.0, 0.0] },
            ],
            ArchKind::Roof => vec![
                ArchSocket { name: "eave_left".into(), local_pos: [-w * 0.5, 0.0, 0.0], local_dir: [-1.0, 0.0, 0.0] },
                ArchSocket { name: "eave_right".into(), local_pos: [w * 0.5, 0.0, 0.0], local_dir: [1.0, 0.0, 0.0] },
                ArchSocket { name: "ridge".into(), local_pos: [0.0, h, 0.0], local_dir: [0.0, 1.0, 0.0] },
            ],
            ArchKind::PipeRun => vec![
                ArchSocket { name: "inlet".into(), local_pos: [-w * 0.5, 0.0, 0.0], local_dir: [-1.0, 0.0, 0.0] },
                ArchSocket { name: "outlet".into(), local_pos: [w * 0.5, h, 0.0], local_dir: [1.0, 0.0, 0.0] },
            ],
        }
    }
}

/// Bake an `ArchBuildComp` into oriented architectural `SplatGpu` surfels.
pub fn bake_arch_build(comp: &ArchBuildComp, kind_id: u16) -> Vec<SplatGpu> {
    let mut out = Vec::new();
    let mut rng = ProcRng::new(comp.seed ^ 0xB7E1_5162);
    let step = comp.splat_res.clamp(0.03, 0.35);
    let w = comp.width.clamp(0.3, 24.0);
    let h = comp.height.clamp(0.3, 24.0);
    let d = comp.depth.clamp(0.12, 24.0);
    let thick = comp.thickness.clamp(0.06, w.min(h) * 0.45);
    let segs = comp.segments.clamp(2, 32) as usize;

    match comp.kind {
        ArchKind::Stairs => {
            let tread_d = d / segs as f32;
            let riser_h = h / segs as f32;
            for i in 0..segs {
                let sh = (i + 1) as f32 * riser_h;
                let cz = d * 0.5 - (i as f32 + 0.5) * tread_d;
                emit_box_surface(
                    &mut out,
                    Vec3::new(0.0, sh * 0.5, cz),
                    Vec3::new(w * 0.5, sh * 0.5, tread_d * 0.5),
                    Quat::IDENTITY,
                    step,
                    comp.primary_color,
                    kind_id,
                    &mut rng,
                    0.06,
                    FootprintShape::Square,
                );
                // Lip nosing trim
                emit_box_surface(
                    &mut out,
                    Vec3::new(0.0, sh - riser_h * 0.12, cz + tread_d * 0.48),
                    Vec3::new(w * 0.51, riser_h * 0.14, 0.035),
                    Quat::IDENTITY,
                    step,
                    comp.trim_color,
                    kind_id,
                    &mut rng,
                    0.04,
                    FootprintShape::Square,
                );
            }
        }
        ArchKind::Arch => {
            let pier_w = thick.clamp(0.18, w * 0.35);
            let inner_r = ((w - 2.0 * pier_w) * 0.5).max(0.25);
            let spring_y = (h - inner_r - pier_w * 0.7).max(h * 0.4);
            // Left & right piers + plinths & imposts
            for sgn in [-1.0_f32, 1.0] {
                let px = sgn * (w * 0.5 - pier_w * 0.5);
                emit_box_surface(
                    &mut out,
                    Vec3::new(px, spring_y * 0.5, 0.0),
                    Vec3::new(pier_w * 0.5, spring_y * 0.5, d * 0.5),
                    Quat::IDENTITY,
                    step,
                    comp.primary_color,
                    kind_id,
                    &mut rng,
                    0.07,
                    FootprintShape::Square,
                );
                // Impost molding
                emit_box_surface(
                    &mut out,
                    Vec3::new(px, spring_y, 0.0),
                    Vec3::new(pier_w * 0.58, 0.08, d * 0.58),
                    Quat::IDENTITY,
                    step,
                    comp.trim_color,
                    kind_id,
                    &mut rng,
                    0.04,
                    FootprintShape::Square,
                );
            }
            // Radial voussoir blocks around arch ring
            let ring_r = inner_r + pier_w * 0.45;
            let v_count = segs.clamp(5, 19) | 1; // odd so center is keystone
            let arc_len = PI * ring_r / v_count as f32;
            for vi in 0..v_count {
                let frac = (vi as f32 + 0.5) / v_count as f32;
                let ang = PI * (1.0 - frac);
                let is_key = vi == v_count / 2;
                let c = Vec3::new(ang.cos() * ring_r, spring_y + ang.sin() * ring_r, 0.0);
                let rot = Quat::from_rotation_z(ang - PI * 0.5);
                let v_thick = pier_w * if is_key { 0.56 } else { 0.46 };
                let v_depth = d * if is_key { 0.56 } else { 0.50 };
                emit_box_surface(
                    &mut out,
                    c,
                    Vec3::new(arc_len * 0.52, v_thick, v_depth),
                    rot,
                    step,
                    if is_key { comp.trim_color } else { comp.primary_color },
                    kind_id,
                    &mut rng,
                    0.06,
                    FootprintShape::Square,
                );
            }
        }
        ArchKind::Pillar => {
            let r = (w.min(d) * 0.38).clamp(0.08, 2.5);
            let base_h = (h * 0.12).clamp(0.12, 0.6);
            let cap_h = (h * 0.11).clamp(0.12, 0.55);
            // Plinth base
            emit_box_surface(
                &mut out,
                Vec3::new(0.0, base_h * 0.5, 0.0),
                Vec3::new(r * 1.32, base_h * 0.5, r * 1.32),
                Quat::IDENTITY,
                step,
                comp.trim_color,
                kind_id,
                &mut rng,
                0.04,
                FootprintShape::Square,
            );
            // Tapered shaft
            emit_tapered_tube(
                &mut out,
                Vec3::new(0.0, base_h, 0.0),
                Vec3::new(0.0, h - cap_h, 0.0),
                r,
                r * 0.88,
                step,
                comp.primary_color,
                comp.primary_color,
                kind_id,
                &mut rng,
                AnimMode::Static,
                0.0,
                0.0,
                0.0,
            );
            // Abacus capital
            emit_box_surface(
                &mut out,
                Vec3::new(0.0, h - cap_h * 0.5, 0.0),
                Vec3::new(r * 1.38, cap_h * 0.5, r * 1.38),
                Quat::IDENTITY,
                step,
                comp.trim_color,
                kind_id,
                &mut rng,
                0.04,
                FootprintShape::Square,
            );
        }
        ArchKind::Fence => {
            let post_w = (thick * 0.35).clamp(0.04, 0.25);
            let posts = (segs / 2).clamp(2, 12);
            for pi in 0..posts {
                let x = -w * 0.5 + (pi as f32 / (posts - 1).max(1) as f32) * w;
                emit_box_surface(
                    &mut out,
                    Vec3::new(x, h * 0.5, 0.0),
                    Vec3::new(post_w, h * 0.5, post_w),
                    Quat::IDENTITY,
                    step,
                    comp.trim_color,
                    kind_id,
                    &mut rng,
                    0.05,
                    FootprintShape::Square,
                );
            }
            // Horizontal rails
            for ry in [h * 0.24, h * 0.78] {
                emit_box_surface(
                    &mut out,
                    Vec3::new(0.0, ry, 0.0),
                    Vec3::new(w * 0.5, post_w * 0.55, post_w * 0.55),
                    Quat::IDENTITY,
                    step,
                    comp.primary_color,
                    kind_id,
                    &mut rng,
                    0.05,
                    FootprintShape::Square,
                );
            }
            // Pickets
            let pickets = (segs * 2).clamp(4, 36);
            for ki in 0..pickets {
                let x = -w * 0.48 + (ki as f32 + 0.5) / pickets as f32 * (w * 0.96);
                emit_box_surface(
                    &mut out,
                    Vec3::new(x, h * 0.48, 0.0),
                    Vec3::new(post_w * 0.42, h * 0.44, post_w * 0.35),
                    Quat::IDENTITY,
                    step,
                    comp.primary_color,
                    kind_id,
                    &mut rng,
                    0.06,
                    FootprintShape::Square,
                );
            }
        }
        ArchKind::Roof => {
            let half_w = w * 0.5;
            let slope_len = (half_w * half_w + h * h).sqrt();
            let angle = h.atan2(half_w);
            let rows = segs.clamp(3, 18);
            let row_len = slope_len / rows as f32;
            for sgn in [-1.0_f32, 1.0] {
                let rot = Quat::from_rotation_z(-sgn * angle);
                for ri in 0..rows {
                    let frac = (ri as f32 + 0.5) / rows as f32;
                    let x = sgn * (half_w * (1.0 - frac));
                    let y = h * frac;
                    let tile_col = shade_rgb(comp.primary_color, 0.90 + 0.16 * ((ri % 2) as f32));
                    emit_box_surface(
                        &mut out,
                        Vec3::new(x, y, 0.0),
                        Vec3::new(row_len * 0.55, thick * 0.16, d * 0.5),
                        rot,
                        step,
                        tile_col,
                        kind_id,
                        &mut rng,
                        0.06,
                        FootprintShape::Square,
                    );
                }
            }
            // Ridge beam
            emit_box_surface(
                &mut out,
                Vec3::new(0.0, h + thick * 0.14, 0.0),
                Vec3::new(thick * 0.25, thick * 0.22, d * 0.52),
                Quat::IDENTITY,
                step,
                comp.trim_color,
                kind_id,
                &mut rng,
                0.04,
                FootprintShape::Square,
            );
        }
        ArchKind::PipeRun => {
            let r = (thick * 0.35).clamp(0.04, 0.6);
            let p0 = Vec3::new(-w * 0.5, 0.0, 0.0);
            let p1 = Vec3::new(0.0, 0.0, 0.0);
            let p2 = Vec3::new(0.0, h, 0.0);
            let p3 = Vec3::new(w * 0.5, h, 0.0);
            for (a, b) in [(p0, p1), (p1, p2), (p2, p3)] {
                emit_tapered_tube(
                    &mut out,
                    a,
                    b,
                    r,
                    r,
                    step,
                    comp.primary_color,
                    comp.primary_color,
                    kind_id,
                    &mut rng,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
                // Flange collars at joints
                let dir = (b - a).normalize_or(Vec3::X);
                emit_tapered_tube(
                    &mut out,
                    a - dir * 0.03,
                    a + dir * 0.04,
                    r * 1.32,
                    r * 1.32,
                    step * 0.85,
                    comp.trim_color,
                    comp.trim_color,
                    kind_id,
                    &mut rng,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
            }
        }
        ArchKind::Wall => {
            let courses = segs.clamp(3, 18);
            let ch = (h - 0.12) / courses as f32;
            let relief = comp.relief_depth.clamp(0.0, 0.15);
            let bricks_per_row = ((w / (ch * 1.8)).round() as usize).clamp(2, 20);
            let bw = w / bricks_per_row as f32;
            for r in 0..courses {
                let stagger = if r % 2 == 1 { 0.5 } else { 0.0 };
                let cy = (r as f32 + 0.5) * ch;
                for c in 0..bricks_per_row {
                    let x0 = -w * 0.5 + ((c as f32 + stagger) % bricks_per_row as f32) * bw;
                    let cx = (x0 + bw * 0.5).clamp(-w * 0.5 + bw * 0.25, w * 0.5 - bw * 0.25);
                    let jitter_d = rng.range(-relief, relief);
                    let bcol = shade_rgb(comp.primary_color, rng.range(0.86, 1.12));
                    emit_box_surface(
                        &mut out,
                        Vec3::new(cx, cy, jitter_d * 0.25),
                        Vec3::new(bw * 0.47, ch * 0.46, d * 0.5 + jitter_d.abs() * 0.35),
                        Quat::IDENTITY,
                        step,
                        bcol,
                        kind_id,
                        &mut rng,
                        0.04,
                        FootprintShape::Square,
                    );
                }
            }
            // Coping trim cap
            emit_box_surface(
                &mut out,
                Vec3::new(0.0, h - 0.06, 0.0),
                Vec3::new(w * 0.52, 0.07, d * 0.58),
                Quat::IDENTITY,
                step,
                comp.trim_color,
                kind_id,
                &mut rng,
                0.04,
                FootprintShape::Square,
            );
        }
    }

    out
}

// ============================================================================
// 4. CableAndClothComp (K.xpbd Hanging Ropes, Bistro Light Strings, Chains & Cloth)
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum CableClothKind {
    HangingRope,
    LightString,
    Chain,
    Banner,
    Awning,
    Cape,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct CableAndClothComp {
    pub kind: CableClothKind,
    pub start_pos: [f32; 3],
    pub end_pos: [f32; 3],
    pub sag: f32,
    pub segments: u16,
    pub radius: f32,
    pub cloth_width: f32,
    pub cloth_height: f32,
    pub primary_color: [u8; 3],
    pub accent_color: [u8; 3],
    pub bulb_count: u8,
    pub bulb_emissive: f32,
    pub wind_sway: f32,
    pub xpbd_iterations: u8,
    pub seed: u32,
    pub splat_res: f32,
}

impl Default for CableAndClothComp {
    fn default() -> Self {
        Self {
            kind: CableClothKind::LightString,
            start_pos: [-2.0, 2.6, 0.0],
            end_pos: [2.0, 2.6, 0.0],
            sag: 0.55,
            segments: 20,
            radius: 0.025,
            cloth_width: 1.4,
            cloth_height: 2.0,
            primary_color: [52, 46, 44],
            accent_color: [255, 212, 128],
            bulb_count: 7,
            bulb_emissive: 1.0,
            wind_sway: 0.08,
            xpbd_iterations: 18,
            seed: 99,
            splat_res: 0.05,
        }
    }
}

/// Lightweight deterministic 1D XPBD distance-constraint catenary solver between two pinned endpoints.
fn solve_xpbd_cable(start: Vec3, end: Vec3, sag: f32, segments: usize, iterations: usize) -> Vec<Vec3> {
    let n = segments.clamp(4, 96);
    let chord = start.distance(end).max(0.05);
    let total_len = (chord * chord + 4.0 * sag.max(0.0).powi(2)).sqrt().max(chord * 1.005);
    let rest_len = total_len / n as f32;

    let mut pos: Vec<Vec3> = (0..=n)
        .map(|i| {
            let t = i as f32 / n as f32;
            let p = start.lerp(end, t);
            p - Vec3::Y * (4.0 * t * (1.0 - t) * sag.max(0.0))
        })
        .collect();

    let grav_step = Vec3::new(0.0, -(sag.max(0.05) * 0.035), 0.0);
    for _ in 0..iterations.clamp(4, 48) {
        for p in pos.iter_mut().take(n).skip(1) {
            *p += grav_step;
        }
        // Gauss-Seidel XPBD distance constraints
        for _ in 0..4 {
            for i in 0..n {
                let p0 = pos[i];
                let p1 = pos[i + 1];
                let d = p1 - p0;
                let dist = d.length().max(1e-5);
                let err = dist - rest_len;
                let corr = d * (err / dist);
                let w0 = if i == 0 { 0.0 } else { 1.0 };
                let w1 = if i + 1 == n { 0.0 } else { 1.0 };
                let wsum = w0 + w1;
                if wsum > 0.0 {
                    pos[i] += corr * (w0 / wsum);
                    pos[i + 1] -= corr * (w1 / wsum);
                }
            }
        }
        pos[0] = start;
        pos[n] = end;
    }
    pos
}

/// Bake a `CableAndClothComp` into XPBD-relaxed rope, Bistro light string, chain, banner, awning, or cape splats.
pub fn bake_cable_and_cloth(comp: &CableAndClothComp, kind_id: u16) -> Vec<SplatGpu> {
    let mut out = Vec::new();
    let mut rng = ProcRng::new(comp.seed ^ 0x6A09_E667);
    let step = comp.splat_res.clamp(0.025, 0.30);
    let wind = comp.wind_sway.clamp(0.0, 0.8);
    let anim = if wind > 0.001 { AnimMode::WindSway } else { AnimMode::Static };

    match comp.kind {
        CableClothKind::HangingRope | CableClothKind::LightString | CableClothKind::Chain => {
            let start = Vec3::from_array(comp.start_pos);
            let end = Vec3::from_array(comp.end_pos);
            let pts = solve_xpbd_cable(
                start,
                end,
                comp.sag.clamp(0.0, 12.0),
                comp.segments as usize,
                comp.xpbd_iterations as usize,
            );
            let r = comp.radius.clamp(0.01, 0.25);
            let seg_n = pts.len().saturating_sub(1).max(1);
            for (i, seg) in pts.windows(2).enumerate() {
                let t0 = i as f32 / seg_n as f32;
                let t1 = (i + 1) as f32 / seg_n as f32;
                let w0 = 4.0 * t0 * (1.0 - t0) * wind;
                let w1 = 4.0 * t1 * (1.0 - t1) * wind;
                if comp.kind == CableClothKind::Chain {
                    // Interlocking alternating oval links
                    let mid = seg[0].lerp(seg[1], 0.5);
                    let dir = (seg[1] - seg[0]).normalize_or(Vec3::X);
                    let (u, v, _) = ortho_basis(dir);
                    let plane_a = if i % 2 == 0 { u } else { v };
                    let link_len = seg[0].distance(seg[1]) * 0.62;
                    let link_w = r * 2.0;
                    for k in 0..8 {
                        let a = k as f32 / 8.0 * TAU;
                        let p = mid + dir * (a.cos() * link_len) + plane_a * (a.sin() * link_w);
                        let n = (plane_a * a.sin() + dir * a.cos()).normalize_or(Vec3::Y);
                        push_disc_surfel(
                            &mut out,
                            p,
                            n,
                            r * 0.95,
                            shade_rgb(comp.primary_color, 0.85 + 0.22 * (k % 2) as f32),
                            kind_id,
                            FootprintShape::HardDisc,
                            0,
                            anim,
                            1.6,
                            (w0 + w1) * 0.5,
                            t0 * 4.0,
                        );
                    }
                } else {
                    emit_tapered_tube(
                        &mut out,
                        seg[0],
                        seg[1],
                        r,
                        r,
                        step.min(r * 2.4).max(0.02),
                        comp.primary_color,
                        comp.primary_color,
                        kind_id,
                        &mut rng,
                        anim,
                        1.7,
                        w0,
                        w1,
                    );
                }
            }

            // Bistro LightString warm bulbs evenly distributed along relaxed cable
            if comp.kind == CableClothKind::LightString && comp.bulb_count > 0 {
                let bulbs = comp.bulb_count.clamp(1, 32) as usize;
                let bulb_r = (r * 3.0).clamp(0.045, 0.18);
                let bright_col = shade_rgb(comp.accent_color, 1.0 + comp.bulb_emissive.clamp(0.0, 2.0) * 0.2);
                for bi in 0..bulbs {
                    let t = (bi as f32 + 0.5) / bulbs as f32;
                    let fidx = t * (pts.len() - 1) as f32;
                    let i0 = (fidx.floor() as usize).min(pts.len() - 1);
                    let i1 = (i0 + 1).min(pts.len() - 1);
                    let anchor = pts[i0].lerp(pts[i1], fidx - i0 as f32);
                    let bulb_center = anchor - Vec3::Y * (bulb_r * 1.45);
                    let sw = 4.0 * t * (1.0 - t) * wind;
                    // Socket stem
                    emit_tapered_tube(
                        &mut out,
                        anchor,
                        bulb_center + Vec3::Y * (bulb_r * 0.85),
                        r * 1.1,
                        r * 1.4,
                        step * 0.8,
                        comp.primary_color,
                        comp.primary_color,
                        kind_id,
                        &mut rng,
                        anim,
                        1.7,
                        sw,
                        sw,
                    );
                    // Glowing lantern sphere (18 surfels)
                    let golden = PI * (3.0 - 5.0_f32.sqrt());
                    for si in 0..18 {
                        let y = 1.0 - (si as f32 + 0.5) / 18.0 * 2.0;
                        let rxy = (1.0 - y * y).max(0.0).sqrt();
                        let th = golden * si as f32;
                        let n = Vec3::new(th.cos() * rxy, y, th.sin() * rxy);
                        push_disc_surfel(
                            &mut out,
                            bulb_center + n * bulb_r,
                            n,
                            bulb_r * 0.58,
                            bright_col,
                            kind_id,
                            FootprintShape::HardDisc,
                            0,
                            anim,
                            1.7,
                            sw,
                            t * 5.0,
                        );
                    }
                }
            }
        }
        CableClothKind::Banner | CableClothKind::Awning | CableClothKind::Cape => {
            let cw = comp.cloth_width.clamp(0.3, 12.0);
            let ch = comp.cloth_height.clamp(0.3, 12.0);
            let nx = ((cw / step).ceil() as usize).clamp(6, 36);
            let ny = ((ch / step).ceil() as usize).clamp(6, 36);
            let dx = cw / nx as f32;
            let dy = ch / ny as f32;

            // Build 2D cloth grid & run XPBD relaxation for natural drape/billow
            let mut grid = vec![Vec3::ZERO; (nx + 1) * (ny + 1)];
            for iy in 0..=ny {
                let v = iy as f32 / ny as f32;
                for ix in 0..=nx {
                    let u = ix as f32 / nx as f32 - 0.5;
                    let p = match comp.kind {
                        CableClothKind::Awning => {
                            // Sloped café canopy with scalloped front valance
                            let slope_v = (v * 1.25).min(1.0);
                            let drop_v = (v - 0.8).max(0.0) * 5.0;
                            let z = slope_v * ch * 0.78;
                            let y = ch * 0.45 * (1.0 - slope_v) - drop_v * ch * 0.25;
                            let sag_y = -(4.0 * (u + 0.5) * (0.5 - u)) * comp.sag * 0.22 * slope_v;
                            Vec3::new(u * cw, y + sag_y, z)
                        }
                        CableClothKind::Cape => {
                            // Flared shoulder-pinned cape with billowing folds
                            let width_scale = 0.65 + 0.65 * v;
                            let billow = (v * PI * 0.85).sin() * comp.sag * 0.45;
                            let pleat = ((u * 5.0 * PI).sin()) * 0.045 * v;
                            Vec3::new(u * cw * width_scale, -v * ch, billow + pleat)
                        }
                        _ => {
                            // Vertical Banner with gentle wind wave
                            let wave = (v * PI * 1.1 + u * 2.0).sin() * comp.sag * 0.22 * v;
                            Vec3::new(u * cw, -v * ch, wave)
                        }
                    };
                    grid[iy * (nx + 1) + ix] = p;
                }
            }

            // Lightweight XPBD structural relaxation (keeps top edge pinned!)
            for _ in 0..comp.xpbd_iterations.clamp(2, 16) {
                for iy in 1..=ny {
                    for ix in 0..=nx {
                        let idx = iy * (nx + 1) + ix;
                        // Vertical link to iy-1
                        let above = grid[(iy - 1) * (nx + 1) + ix];
                        let d = grid[idx] - above;
                        let dist = d.length().max(1e-5);
                        grid[idx] = above + d * (dy / dist);
                        // Horizontal link to ix-1
                        if ix > 0 {
                            let left = grid[iy * (nx + 1) + (ix - 1)];
                            let dh = grid[idx] - left;
                            let dh_len = dh.length().max(1e-5);
                            let err = (dh_len - dx) * 0.25;
                            let corr = dh * (err / dh_len);
                            grid[idx] -= corr;
                            grid[iy * (nx + 1) + (ix - 1)] += corr;
                        }
                    }
                }
            }

            // Crossbar for Banner
            if comp.kind == CableClothKind::Banner {
                emit_tapered_tube(
                    &mut out,
                    Vec3::new(-cw * 0.56, 0.03, 0.0),
                    Vec3::new(cw * 0.56, 0.03, 0.0),
                    0.035,
                    0.035,
                    step,
                    comp.accent_color,
                    comp.accent_color,
                    kind_id,
                    &mut rng,
                    AnimMode::Static,
                    0.0,
                    0.0,
                    0.0,
                );
            }

            // Emit double-sided oriented cloth surfels
            for iy in 0..ny {
                let v = (iy as f32 + 0.5) / ny as f32;
                for ix in 0..nx {
                    let u = (ix as f32 + 0.5) / nx as f32;
                    // Swallowtail notch at banner bottom
                    if comp.kind == CableClothKind::Banner && v > 0.78 {
                        let notch = 0.78 + (u - 0.5).abs() * 0.44;
                        if v > notch {
                            continue;
                        }
                    }
                    // Scalloped hem on awning front valance
                    if comp.kind == CableClothKind::Awning && v > 0.88 {
                        let scallop = 0.90 + 0.10 * ((u * 8.0 * PI).sin().abs());
                        if v > scallop {
                            continue;
                        }
                    }
                    let p00 = grid[iy * (nx + 1) + ix];
                    let p10 = grid[iy * (nx + 1) + (ix + 1)];
                    let p01 = grid[(iy + 1) * (nx + 1) + ix];
                    let p11 = grid[(iy + 1) * (nx + 1) + (ix + 1)];
                    let center = (p00 + p10 + p01 + p11) * 0.25;
                    let tu = (p10 - p00).normalize_or(Vec3::X);
                    let tv = (p01 - p00).normalize_or(Vec3::NEG_Y);
                    let n = tu.cross(tv).normalize_or(Vec3::Z);

                    let col = match comp.kind {
                        CableClothKind::Awning => {
                            if ((u * 8.0).floor() as i32) % 2 == 0 {
                                comp.primary_color
                            } else {
                                comp.accent_color
                            }
                        }
                        CableClothKind::Banner => {
                            if (u - 0.5).abs() < 0.14 || (v > 0.32 && v < 0.44) {
                                comp.accent_color
                            } else {
                                comp.primary_color
                            }
                        }
                        _ => {
                            if v > 0.86 {
                                comp.accent_color
                            } else {
                                comp.primary_color
                            }
                        }
                    };
                    let sw = wind * v * v;
                    for sgn in [1.0_f32, -1.0] {
                        push_surfel(
                            &mut out,
                            center + n * (sgn * 0.008),
                            tu,
                            tv,
                            n * sgn,
                            dx * 0.64,
                            dy * 0.64,
                            step * 0.22,
                            col,
                            kind_id,
                            FootprintShape::Square,
                            0,
                            anim,
                            2.0,
                            sw,
                            u * 3.0 + v * 2.0,
                        );
                    }
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase3_all_procedural_generators_produce_valid_finite_splats() {
        // 1. VegetationComp across all 6 kinds + 4 canopy styles
        for kind in [
            VegetationKind::Tree,
            VegetationKind::Bush,
            VegetationKind::GrassTuft,
            VegetationKind::Fern,
            VegetationKind::Flower,
            VegetationKind::SurfaceVine,
        ] {
            let comp = VegetationComp { kind, ..Default::default() };
            let splats = bake_vegetation(&comp, 10);
            assert!(
                splats.len() >= 24,
                "VegetationKind::{kind:?} should produce >=24 splats, got {}",
                splats.len()
            );
            assert!(splats.iter().all(|s| s.position().is_finite()));
        }
        for style in [
            CanopyStyle::BillowCloud,
            CanopyStyle::ConiferTiers,
            CanopyStyle::WeepingWillow,
            CanopyStyle::PalmFronds,
        ] {
            let comp = VegetationComp {
                kind: VegetationKind::Tree,
                canopy_style: style,
                ..Default::default()
            };
            let splats = bake_vegetation(&comp, 11);
            assert!(splats.len() >= 150, "CanopyStyle::{style:?} too sparse: {}", splats.len());
        }

        // 2. GeoFormComp across all 8 kinds
        for kind in [
            GeoFormKind::LayeredRock,
            GeoFormKind::Boulder,
            GeoFormKind::BasaltColumns,
            GeoFormKind::Stalactite,
            GeoFormKind::Icicle,
            GeoFormKind::CrystalCluster,
            GeoFormKind::SnowDrift,
            GeoFormKind::Frost,
        ] {
            let comp = GeoFormComp { kind, ..Default::default() };
            let splats = bake_geo_form(&comp, 12);
            assert!(
                splats.len() >= 40,
                "GeoFormKind::{kind:?} should produce >=40 splats, got {}",
                splats.len()
            );
            assert!(splats.iter().all(|s| s.position().is_finite()));
        }

        // 3. ArchBuildComp across all 7 kinds + modular socket snap points
        for kind in [
            ArchKind::Stairs,
            ArchKind::Arch,
            ArchKind::Pillar,
            ArchKind::Fence,
            ArchKind::Roof,
            ArchKind::PipeRun,
            ArchKind::Wall,
        ] {
            let comp = ArchBuildComp { kind, ..Default::default() };
            assert!(
                comp.compute_sockets().len() >= 2,
                "ArchKind::{kind:?} must expose >=2 K.build sockets"
            );
            let splats = bake_arch_build(&comp, 13);
            assert!(
                splats.len() >= 80,
                "ArchKind::{kind:?} should produce >=80 splats, got {}",
                splats.len()
            );
            assert!(splats.iter().all(|s| s.position().is_finite()));
        }

        // 4. CableAndClothComp across all 6 kinds
        for kind in [
            CableClothKind::HangingRope,
            CableClothKind::LightString,
            CableClothKind::Chain,
            CableClothKind::Banner,
            CableClothKind::Awning,
            CableClothKind::Cape,
        ] {
            let comp = CableAndClothComp { kind, ..Default::default() };
            let splats = bake_cable_and_cloth(&comp, 14);
            assert!(
                splats.len() >= 60,
                "CableClothKind::{kind:?} should produce >=60 splats, got {}",
                splats.len()
            );
            assert!(splats.iter().all(|s| s.position().is_finite()));
        }
    }
}
