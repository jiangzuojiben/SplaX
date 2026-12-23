//! Spatially-scoped, severity-classified GI light invalidation tracker.
//!
//! Decouples "GI needs to update" from "GI must discard temporal history":
//! - Tracks global illumination drivers (sun, sky, GI params, emissives) and individual local/area
//!   lights by persistent `stable_id` against their last committed GI baseline (immune to
//!   camera-dependent light array sorting and monotonic slow-ramp stalling).
//! - Culls out-of-scene lights whose influence spheres never intersect the scene AABB.
//! - Classifies changes into `None`, `Smooth` (continuous modulation -> preserve Welford history,
//!   steady 32-ray sampling, spatially scoped), or `Shock` (toggles/steps/teleports -> fast
//!   adaptive convergence + priority queue draining + extended settle window).

use std::collections::{HashMap, HashSet};

use bytemuck::{Pod, Zeroable};
use engine_core::lighting::{
    LocalLightKind, SceneLightingInput, srgb_f32_to_linear_clamped,
};
use glam::Vec3;

use crate::lighting::PreparedFrameLighting;

/// Maximum number of spatially-scoped dirty spheres uploaded per frame to `cs_sc_evict` / `cs_wrc_evict`.
pub const GI_MAX_DIRTY_SPHERES: usize = 16;

/// `GiInvalidationUniform::meta[0]` values.
pub const GI_INVAL_MODE_NONE: u32 = 0;
pub const GI_INVAL_MODE_SMOOTH: u32 = 1;
pub const GI_INVAL_MODE_SHOCK: u32 = 2;

/// 272-byte uniform shared by `cs_sc_evict` and `cs_wrc_evict` (strictly 16-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GiInvalidationUniform {
    /// `[global_mode (0=none, 1=smooth, 2=shock), sphere_count (0..=16), shock_epoch, flags]`
    pub meta: [u32; 4],
    /// Each entry: `[cx, cy, cz, signed_radius]`
    /// - `signed_radius > 0.0`: Smooth dirty sphere of radius `r`
    /// - `signed_radius < 0.0`: Shock dirty sphere of radius `-r`
    pub spheres: [[f32; 4]; GI_MAX_DIRTY_SPHERES],
}

const _: () = assert!(std::mem::size_of::<GiInvalidationUniform>() == 16 + GI_MAX_DIRTY_SPHERES * 16);
const _: () = assert!(std::mem::size_of::<GiInvalidationUniform>() == 272);

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GiChangeSeverity {
    None = 0,
    Smooth = 1,
    Shock = 2,
}

impl GiChangeSeverity {
    #[inline]
    pub fn as_u32(self) -> u32 {
        self as u32
    }
}

#[derive(Copy, Clone, Debug)]
pub struct GiChangePlan {
    pub severity: GiChangeSeverity,
    pub is_global: bool,
    pub has_local_dirty: bool,
    pub uniform: GiInvalidationUniform,
}

impl Default for GiChangePlan {
    fn default() -> Self {
        Self {
            severity: GiChangeSeverity::None,
            is_global: false,
            has_local_dirty: false,
            uniform: GiInvalidationUniform::default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct GiGlobalBaseline {
    sun_dir: Vec3,
    sun_rad: Vec3,
    dir_shadows_on: bool,
    sky_zenith_rad: Vec3,
    sky_horizon_rad: Vec3,
    sky_ground_rad: Vec3,
    sky_proc_atmo: bool,
    gi_intensity: f32,
    gi_bounce_sat: f32,
    gi_diffuse_boost: f32,
    gi_debug_mask: u32,
    emissive_sig: (u64, u64, bool),
}

#[derive(Clone, Copy, Debug)]
struct TrackedGiLight {
    pos: Vec3,
    dir: Vec3,
    radius: f32,
    rad_rgb: Vec3,
    power_lum: f32,
    kind_tag: u8, // 0=Point, 1=Spot, 2=Area/Rect
    intersects_scene: bool,
}

#[derive(Clone, Copy, Debug)]
struct DirtySphere {
    center: Vec3,
    radius: f32,
    severity: GiChangeSeverity,
}

/// Persistent CPU-side GI lighting change classifier (zero steady-state heap allocations).
pub struct GiLightingTracker {
    initialized: bool,
    global: Option<GiGlobalBaseline>,
    lights: HashMap<u64, TrackedGiLight>,
    shock_epoch: u32,
    // Reusable per-frame scratch buffers to avoid hot-path allocations
    seen_keys: HashSet<u64>,
    removed_keys: Vec<u64>,
    dirty_spheres: Vec<DirtySphere>,
    fallback_counts: HashMap<u64, u32>,
}

impl Default for GiLightingTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl GiLightingTracker {
    pub fn new() -> Self {
        Self {
            initialized: false,
            global: None,
            lights: HashMap::with_capacity(64),
            shock_epoch: 0,
            seen_keys: HashSet::with_capacity(64),
            removed_keys: Vec::with_capacity(16),
            dirty_spheres: Vec::with_capacity(32),
            fallback_counts: HashMap::with_capacity(32),
        }
    }

    /// Clear committed baseline (call on full cache reset, pool generation change, or scene bounds change).
    pub fn reset(&mut self) {
        self.initialized = false;
        self.global = None;
        self.lights.clear();
        self.seen_keys.clear();
        self.removed_keys.clear();
        self.dirty_spheres.clear();
        self.fallback_counts.clear();
    }

    /// Evaluate lighting differences against the last committed GI baseline and produce a
    /// `GiChangePlan` with spatially-scoped `GiInvalidationUniform` payload.
    pub fn evaluate(
        &mut self,
        scene_lighting: &SceneLightingInput,
        prepared: &PreparedFrameLighting,
        sun_relight: [f32; 4],
        sun_color: [f32; 4],
        emissive_sig: (u64, u64, bool),
        geometry_changed: bool,
    ) -> GiChangePlan {
        let cur_global = build_global_baseline(prepared, sun_relight, sun_color, emissive_sig);
        let bmin = Vec3::from(scene_lighting.scene_bounds_min) - Vec3::splat(0.5);
        let bmax = Vec3::from(scene_lighting.scene_bounds_max) + Vec3::splat(0.5);

        self.seen_keys.clear();
        self.removed_keys.clear();
        self.dirty_spheres.clear();
        self.fallback_counts.clear();

        if !self.initialized {
            // First frame after init/reset: record baseline without emitting spurious shock
            // (cold-start allocation / force_reset already populates all caches fresh).
            self.global = Some(cur_global);
            self.lights.clear();
            self.collect_initial_lights(scene_lighting, bmin, bmax);
            self.initialized = true;
            return GiChangePlan::default();
        }

        // 1. Evaluate global lighting drivers against committed global baseline
        let mut global_sev = if geometry_changed {
            GiChangeSeverity::Shock
        } else {
            GiChangeSeverity::None
        };
        if let Some(prev_g) = self.global {
            let g_diff = classify_global_change(&prev_g, &cur_global);
            if g_diff > global_sev {
                global_sev = g_diff;
            }
            if g_diff != GiChangeSeverity::None {
                self.global = Some(cur_global);
            }
        } else {
            self.global = Some(cur_global);
        }

        // 2. Evaluate local punctual & area lights by persistent ID against committed per-light baselines
        let mut max_local_sev = GiChangeSeverity::None;

        // Punctual lights (Point / Spot / legacy Rect promoted to Area)
        for l in &scene_lighting.local_lights {
            if l.intensity <= 0.0 || l.radius <= 0.01 {
                continue;
            }
            let pos = Vec3::from(l.position);
            let dir = Vec3::from(l.direction).normalize_or_zero();
            let dir = if dir.length_squared() > 1e-4 { dir } else { Vec3::NEG_Y };
            let radius = l.radius.max(0.05);
            let kind_tag: u8 = match l.kind {
                LocalLightKind::Point => 0,
                LocalLightKind::Spot => 1,
                LocalLightKind::Rect => 2,
            };
            let area_scale = if l.kind == LocalLightKind::Rect {
                (l.rect_width.max(0.05) * l.rect_height.max(0.05)).clamp(0.1, 16.0)
            } else {
                1.0
            };
            let rad_rgb = Vec3::new(
                srgb_f32_to_linear_clamped(l.color_srgb[0]),
                srgb_f32_to_linear_clamped(l.color_srgb[1]),
                srgb_f32_to_linear_clamped(l.color_srgb[2]),
            ) * (l.intensity.max(0.0) * area_scale);
            let tracked = TrackedGiLight {
                pos,
                dir,
                radius,
                rad_rgb,
                power_lum: rgb_lum(rad_rgb),
                kind_tag,
                intersects_scene: sphere_intersects_aabb(pos, radius, bmin, bmax),
            };
            let key = self.resolve_light_key(l.stable_id, kind_tag, pos, radius);
            let sev = self.diff_and_update_light(key, tracked);
            if sev > max_local_sev {
                max_local_sev = sev;
            }
        }

        // Area lights (Rect / Disk / Tube)
        for al in &scene_lighting.area_lights {
            if al.intensity <= 0.0 || al.radius <= 0.01 {
                continue;
            }
            let pos = Vec3::from(al.position);
            let dir = Vec3::from(al.normal).normalize_or_zero();
            let dir = if dir.length_squared() > 1e-4 { dir } else { Vec3::NEG_Y };
            let half_ext = (al.width * 0.5).hypot(al.height * 0.5).max(al.tube_radius);
            let radius = al.radius.max(0.05) + half_ext;
            let eff_area = (al.width.max(0.05) * al.height.max(0.05)).clamp(0.1, 16.0);
            let rad_rgb = Vec3::new(
                srgb_f32_to_linear_clamped(al.color_srgb[0]),
                srgb_f32_to_linear_clamped(al.color_srgb[1]),
                srgb_f32_to_linear_clamped(al.color_srgb[2]),
            ) * (al.intensity.max(0.0) * eff_area);
            let kind_tag: u8 = 2;
            let tracked = TrackedGiLight {
                pos,
                dir,
                radius,
                rad_rgb,
                power_lum: rgb_lum(rad_rgb),
                kind_tag,
                intersects_scene: sphere_intersects_aabb(pos, radius, bmin, bmax),
            };
            let key = self.resolve_light_key(al.stable_id, kind_tag, pos, radius);
            let sev = self.diff_and_update_light(key, tracked);
            if sev > max_local_sev {
                max_local_sev = sev;
            }
        }

        // Removed / disabled lights that previously intersected the scene
        for (&k, prev) in &self.lights {
            if !self.seen_keys.contains(&k) {
                self.removed_keys.push(k);
                if prev.intersects_scene && prev.power_lum > 1e-3 {
                    let r_gi = expand_gi_radius(prev.radius, prev.power_lum, GiChangeSeverity::Shock);
                    self.dirty_spheres.push(DirtySphere {
                        center: prev.pos,
                        radius: r_gi,
                        severity: GiChangeSeverity::Shock,
                    });
                    max_local_sev = GiChangeSeverity::Shock;
                }
            }
        }
        for k in self.removed_keys.drain(..) {
            self.lights.remove(&k);
        }

        // 3. Coalesce dirty spheres down to <= GI_MAX_DIRTY_SPHERES (overflow promotes cleanly to global)
        if global_sev == GiChangeSeverity::Shock {
            // Global shock already covers 100% of entries; no spheres needed.
            self.dirty_spheres.clear();
        } else if global_sev == GiChangeSeverity::Smooth {
            // Global smooth already covers smooth entries; keep only local shock spheres.
            self.dirty_spheres.retain(|s| s.severity == GiChangeSeverity::Shock);
        }

        coalesce_dirty_spheres(&mut self.dirty_spheres, &mut global_sev);

        let severity = global_sev.max(max_local_sev);
        if severity == GiChangeSeverity::Shock {
            self.shock_epoch = self.shock_epoch.wrapping_add(1).max(1);
        }

        let mut uniform = GiInvalidationUniform::default();
        let sphere_cnt = self.dirty_spheres.len().min(GI_MAX_DIRTY_SPHERES);
        uniform.meta = [
            global_sev.as_u32(),
            sphere_cnt as u32,
            self.shock_epoch,
            0,
        ];
        for (i, sp) in self.dirty_spheres.iter().take(sphere_cnt).enumerate() {
            let signed_r = match sp.severity {
                GiChangeSeverity::Shock => -sp.radius.max(0.1),
                GiChangeSeverity::Smooth => sp.radius.max(0.1),
                GiChangeSeverity::None => 0.0,
            };
            uniform.spheres[i] = [sp.center.x, sp.center.y, sp.center.z, signed_r];
        }

        GiChangePlan {
            severity,
            is_global: global_sev != GiChangeSeverity::None,
            has_local_dirty: sphere_cnt > 0,
            uniform,
        }
    }

    fn collect_initial_lights(&mut self, scene_lighting: &SceneLightingInput, bmin: Vec3, bmax: Vec3) {
        for l in &scene_lighting.local_lights {
            if l.intensity <= 0.0 || l.radius <= 0.01 {
                continue;
            }
            let pos = Vec3::from(l.position);
            let dir = Vec3::from(l.direction).normalize_or_zero();
            let dir = if dir.length_squared() > 1e-4 { dir } else { Vec3::NEG_Y };
            let radius = l.radius.max(0.05);
            let kind_tag: u8 = match l.kind {
                LocalLightKind::Point => 0,
                LocalLightKind::Spot => 1,
                LocalLightKind::Rect => 2,
            };
            let area_scale = if l.kind == LocalLightKind::Rect {
                (l.rect_width.max(0.05) * l.rect_height.max(0.05)).clamp(0.1, 16.0)
            } else {
                1.0
            };
            let rad_rgb = Vec3::new(
                srgb_f32_to_linear_clamped(l.color_srgb[0]),
                srgb_f32_to_linear_clamped(l.color_srgb[1]),
                srgb_f32_to_linear_clamped(l.color_srgb[2]),
            ) * (l.intensity.max(0.0) * area_scale);
            let key = self.resolve_light_key(l.stable_id, kind_tag, pos, radius);
            self.lights.insert(
                key,
                TrackedGiLight {
                    pos,
                    dir,
                    radius,
                    rad_rgb,
                    power_lum: rgb_lum(rad_rgb),
                    kind_tag,
                    intersects_scene: sphere_intersects_aabb(pos, radius, bmin, bmax),
                },
            );
        }
        for al in &scene_lighting.area_lights {
            if al.intensity <= 0.0 || al.radius <= 0.01 {
                continue;
            }
            let pos = Vec3::from(al.position);
            let dir = Vec3::from(al.normal).normalize_or_zero();
            let dir = if dir.length_squared() > 1e-4 { dir } else { Vec3::NEG_Y };
            let half_ext = (al.width * 0.5).hypot(al.height * 0.5).max(al.tube_radius);
            let radius = al.radius.max(0.05) + half_ext;
            let eff_area = (al.width.max(0.05) * al.height.max(0.05)).clamp(0.1, 16.0);
            let rad_rgb = Vec3::new(
                srgb_f32_to_linear_clamped(al.color_srgb[0]),
                srgb_f32_to_linear_clamped(al.color_srgb[1]),
                srgb_f32_to_linear_clamped(al.color_srgb[2]),
            ) * (al.intensity.max(0.0) * eff_area);
            let key = self.resolve_light_key(al.stable_id, 2, pos, radius);
            self.lights.insert(
                key,
                TrackedGiLight {
                    pos,
                    dir,
                    radius,
                    rad_rgb,
                    power_lum: rgb_lum(rad_rgb),
                    kind_tag: 2,
                    intersects_scene: sphere_intersects_aabb(pos, radius, bmin, bmax),
                },
            );
        }
    }

    #[inline]
    fn resolve_light_key(&mut self, stable_id: u64, kind_tag: u8, pos: Vec3, radius: f32) -> u64 {
        if stable_id != 0 {
            return stable_id;
        }
        // Fallback key for synthetic/test lights without ECS EntityId: independent of intensity/color and camera!
        let base = fallback_light_hash(kind_tag, pos, radius);
        let occ = self.fallback_counts.entry(base).or_insert(0);
        let k = base.wrapping_add((*occ as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        *occ += 1;
        // High bit distinguishes fallback hashes from ECS stable_ids
        k | (1u64 << 63)
    }

    fn diff_and_update_light(&mut self, key: u64, cur: TrackedGiLight) -> GiChangeSeverity {
        self.seen_keys.insert(key);
        let Some(&prev) = self.lights.get(&key) else {
            self.lights.insert(key, cur);
            if cur.intersects_scene && cur.power_lum > 1e-3 {
                let r_gi = expand_gi_radius(cur.radius, cur.power_lum, GiChangeSeverity::Shock);
                self.dirty_spheres.push(DirtySphere {
                    center: cur.pos,
                    radius: r_gi,
                    severity: GiChangeSeverity::Shock,
                });
                return GiChangeSeverity::Shock;
            }
            return GiChangeSeverity::None;
        };

        // Neither previous nor current influence sphere intersects scene geometry -> zero GI impact!
        if !prev.intersects_scene && !cur.intersects_scene {
            self.lights.insert(key, cur);
            return GiChangeSeverity::None;
        }

        let pos_d = cur.pos.distance(prev.pos);
        let rad_d = (cur.radius - prev.radius).abs();
        let rgb_d = (cur.rad_rgb - prev.rad_rgb).length();
        let power_d = (cur.power_lum - prev.power_lum).abs();
        let max_lum = cur.power_lum.max(prev.power_lum).max(1e-4);
        let rel_lum = rgb_d / max_lum;
        let ratio = (cur.power_lum + 1e-4) / (prev.power_lum + 1e-4);
        let dir_cos = cur.dir.dot(prev.dir);

        let shock = cur.kind_tag != prev.kind_tag
            || cur.intersects_scene != prev.intersects_scene
            || ((prev.power_lum <= 1e-3) != (cur.power_lum <= 1e-3))
            || ((ratio >= 1.8 || ratio <= 0.55 || rel_lum >= 0.60) && rgb_d >= 0.15)
            || pos_d >= (prev.radius.max(cur.radius) * 0.35).max(0.5)
            || rad_d >= prev.radius.max(0.1) * 0.35
            || (cur.kind_tag != 0 && dir_cos < 20.0_f32.to_radians().cos());

        let sev = if shock {
            GiChangeSeverity::Shock
        } else {
            let smooth = (rel_lum >= 0.02 && rgb_d >= 0.01)
                || pos_d >= (cur.radius * 0.01).max(0.05)
                || rad_d >= cur.radius * 0.02
                || (cur.kind_tag != 0 && dir_cos < 2.0_f32.to_radians().cos());
            if smooth {
                GiChangeSeverity::Smooth
            } else {
                GiChangeSeverity::None
            }
        };

        if sev == GiChangeSeverity::None {
            // Preserve committed baseline so monotonic slow ramps accumulate until crossing 2%!
            return GiChangeSeverity::None;
        }

        // Advance committed baseline for this light and emit spatial dirty sphere(s) covering old + new!
        self.lights.insert(key, cur);
        let eff_power_delta = power_d.max(cur.power_lum.max(prev.power_lum) * 0.25);
        let r_prev = expand_gi_radius(prev.radius, eff_power_delta, sev);
        let r_cur = expand_gi_radius(cur.radius, eff_power_delta, sev);

        if prev.intersects_scene && cur.intersects_scene {
            if pos_d <= 0.25 * r_cur.min(r_prev) {
                let mid = (prev.pos + cur.pos) * 0.5;
                let r_union = r_prev.max(r_cur) + pos_d * 0.5;
                self.dirty_spheres.push(DirtySphere {
                    center: mid,
                    radius: r_union,
                    severity: sev,
                });
            } else {
                // Moved significantly: emit both old (darkening) and new (brightening) spheres
                self.dirty_spheres.push(DirtySphere {
                    center: prev.pos,
                    radius: r_prev,
                    severity: sev,
                });
                self.dirty_spheres.push(DirtySphere {
                    center: cur.pos,
                    radius: r_cur,
                    severity: sev,
                });
            }
        } else if cur.intersects_scene {
            self.dirty_spheres.push(DirtySphere {
                center: cur.pos,
                radius: r_cur,
                severity: sev,
            });
        } else {
            self.dirty_spheres.push(DirtySphere {
                center: prev.pos,
                radius: r_prev,
                severity: sev,
            });
        }

        sev
    }
}

#[inline]
pub fn sphere_intersects_aabb(center: Vec3, radius: f32, bmin: Vec3, bmax: Vec3) -> bool {
    let closest = center.clamp(bmin, bmax);
    center.distance_squared(closest) <= radius * radius
}

#[inline]
fn rgb_lum(c: Vec3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

#[inline]
fn expand_gi_radius(light_radius: f32, power_delta: f32, sev: GiChangeSeverity) -> f32 {
    let r = light_radius.max(0.25);
    match sev {
        GiChangeSeverity::None => 0.0,
        GiChangeSeverity::Smooth => (r * 1.75 + 2.0).min(r * 2.5).min(48.0),
        GiChangeSeverity::Shock => {
            let base = r * 2.5 + 4.0;
            let flash_pad = if power_delta > 15.0 {
                (power_delta.sqrt() * 1.5).min(24.0)
            } else {
                0.0
            };
            (base + flash_pad).min(64.0)
        }
    }
}

fn fallback_light_hash(kind_tag: u8, pos: Vec3, radius: f32) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    kind_tag.hash(&mut h);
    ((pos.x * 20.0).round() as i32).hash(&mut h);
    ((pos.y * 20.0).round() as i32).hash(&mut h);
    ((pos.z * 20.0).round() as i32).hash(&mut h);
    ((radius * 10.0).round() as i32).hash(&mut h);
    h.finish()
}

fn build_global_baseline(
    prepared: &PreparedFrameLighting,
    sun_relight: [f32; 4],
    sun_color: [f32; 4],
    emissive_sig: (u64, u64, bool),
) -> GiGlobalBaseline {
    let sun_dir = Vec3::new(sun_relight[0], sun_relight[1], sun_relight[2]).normalize_or_zero();
    let sun_rad = Vec3::new(sun_color[0], sun_color[1], sun_color[2]) * sun_color[3].max(0.0);
    let sky_int = prepared.uniform.sky_zenith[3].max(0.0);
    let sky_zenith_rad = Vec3::new(
        prepared.uniform.sky_zenith[0],
        prepared.uniform.sky_zenith[1],
        prepared.uniform.sky_zenith[2],
    ) * sky_int;
    let sky_horizon_rad = Vec3::new(
        prepared.uniform.sky_horizon[0],
        prepared.uniform.sky_horizon[1],
        prepared.uniform.sky_horizon[2],
    ) * sky_int;
    let sky_ground_rad = Vec3::new(
        prepared.uniform.sky_ground[0],
        prepared.uniform.sky_ground[1],
        prepared.uniform.sky_ground[2],
    ) * sky_int;

    GiGlobalBaseline {
        sun_dir,
        sun_rad,
        dir_shadows_on: prepared.dir_shadows_on,
        sky_zenith_rad,
        sky_horizon_rad,
        sky_ground_rad,
        sky_proc_atmo: prepared.uniform.sky_horizon[3] > 0.5,
        gi_intensity: prepared.uniform.gi_weights[0],
        gi_bounce_sat: prepared.uniform.ao_gi_params[3],
        gi_diffuse_boost: prepared.uniform.rc_gi_params[1],
        gi_debug_mask: prepared.uniform.debug_flags[0] & (4u32 | 128u32 | 1024u32),
        emissive_sig,
    }
}

fn classify_global_change(prev: &GiGlobalBaseline, cur: &GiGlobalBaseline) -> GiChangeSeverity {
    if prev.dir_shadows_on != cur.dir_shadows_on
        || prev.gi_debug_mask != cur.gi_debug_mask
        || prev.emissive_sig != cur.emissive_sig
        || prev.sky_proc_atmo != cur.sky_proc_atmo
    {
        return GiChangeSeverity::Shock;
    }

    let mut sev = GiChangeSeverity::None;

    // 1. Sun radiance & angle
    let prev_sun_lum = rgb_lum(prev.sun_rad);
    let cur_sun_lum = rgb_lum(cur.sun_rad);
    let sun_rgb_d = (cur.sun_rad - prev.sun_rad).length();
    let sun_max_lum = prev_sun_lum.max(cur_sun_lum).max(1e-4);
    let sun_rel = sun_rgb_d / sun_max_lum;
    let sun_toggled = (prev_sun_lum <= 1e-4) != (cur_sun_lum <= 1e-4);
    let sun_active = prev_sun_lum > 1e-4 && cur_sun_lum > 1e-4;
    let sun_cos = prev.sun_dir.dot(cur.sun_dir);

    if sun_toggled
        || (sun_rel >= 0.35 && sun_rgb_d >= 0.08)
        || (sun_active && sun_cos < 8.0_f32.to_radians().cos())
    {
        return GiChangeSeverity::Shock;
    }
    if (sun_rel >= 0.02 && sun_rgb_d >= 0.005)
        || (sun_active && sun_cos < 0.75_f32.to_radians().cos())
    {
        sev = sev.max(GiChangeSeverity::Smooth);
    }

    // 2. Sky zenith + horizon + ground radiance
    let prev_sky = (prev.sky_zenith_rad + prev.sky_horizon_rad + prev.sky_ground_rad) * (1.0 / 3.0);
    let cur_sky = (cur.sky_zenith_rad + cur.sky_horizon_rad + cur.sky_ground_rad) * (1.0 / 3.0);
    let prev_sky_lum = rgb_lum(prev_sky);
    let cur_sky_lum = rgb_lum(cur_sky);
    let sky_d = ((cur.sky_zenith_rad - prev.sky_zenith_rad).length()
        + (cur.sky_horizon_rad - prev.sky_horizon_rad).length()
        + (cur.sky_ground_rad - prev.sky_ground_rad).length())
        * (1.0 / 3.0);
    let sky_rel = sky_d / prev_sky_lum.max(cur_sky_lum).max(1e-4);
    let sky_toggled = (prev_sky_lum <= 1e-4) != (cur_sky_lum <= 1e-4);

    if sky_toggled || (sky_rel >= 0.35 && sky_d >= 0.08) {
        return GiChangeSeverity::Shock;
    }
    if sky_rel >= 0.02 && sky_d >= 0.005 {
        sev = sev.max(GiChangeSeverity::Smooth);
    }

    // 3. GI scalar parameters
    let int_d = (cur.gi_intensity - prev.gi_intensity).abs();
    let sat_d = (cur.gi_bounce_sat - prev.gi_bounce_sat).abs();
    let boost_d = (cur.gi_diffuse_boost - prev.gi_diffuse_boost).abs();
    if ((prev.gi_intensity <= 1e-4) != (cur.gi_intensity <= 1e-4))
        || int_d >= 0.25
        || sat_d >= 0.35
        || boost_d >= 0.25
    {
        return GiChangeSeverity::Shock;
    }
    if int_d >= 0.02 || sat_d >= 0.02 || boost_d >= 0.02 {
        sev = sev.max(GiChangeSeverity::Smooth);
    }

    sev
}

fn coalesce_dirty_spheres(spheres: &mut Vec<DirtySphere>, global_sev: &mut GiChangeSeverity) {
    // Merge closest pair greedily until <= GI_MAX_DIRTY_SPHERES
    while spheres.len() > GI_MAX_DIRTY_SPHERES {
        let mut best_i = 0usize;
        let mut best_j = 1usize;
        let mut best_cost = f32::INFINITY;
        for i in 0..spheres.len() {
            for j in (i + 1)..spheres.len() {
                let d = spheres[i].center.distance(spheres[j].center);
                let union_r = 0.5 * (d + spheres[i].radius + spheres[j].radius);
                let same_sev_pen = if spheres[i].severity == spheres[j].severity { 1.0 } else { 1.5 };
                let cost = union_r * same_sev_pen;
                if cost < best_cost {
                    best_cost = cost;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        let a = spheres[best_i];
        let b = spheres[best_j];
        let d = a.center.distance(b.center);
        let merged = if d + b.radius <= a.radius {
            DirtySphere {
                center: a.center,
                radius: a.radius,
                severity: a.severity.max(b.severity),
            }
        } else if d + a.radius <= b.radius {
            DirtySphere {
                center: b.center,
                radius: b.radius,
                severity: a.severity.max(b.severity),
            }
        } else {
            let new_r = 0.5 * (d + a.radius + b.radius);
            let dir = if d > 1e-4 { (b.center - a.center) / d } else { Vec3::ZERO };
            let new_c = a.center + dir * (new_r - a.radius);
            DirtySphere {
                center: new_c,
                radius: new_r,
                severity: a.severity.max(b.severity),
            }
        };
        spheres[best_i] = merged;
        spheres.swap_remove(best_j);
    }

    // Sanity check: if any sphere grew absurdly huge after merges, promote cleanly
    if spheres.len() > GI_MAX_DIRTY_SPHERES {
        let mut max_s = GiChangeSeverity::None;
        for s in spheres.drain(..) {
            max_s = max_s.max(s.severity);
        }
        *global_sev = (*global_sev).max(max_s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::camera::OrbitCamera;
    use engine_core::lighting::{SceneAreaLight, SceneLocalLight};
    use engine_render_config::render_settings::RenderSettings;
    use crate::lighting::prepare_frame_lighting;

    fn make_base_scene() -> (SceneLightingInput, OrbitCamera, RenderSettings) {
        let mut input = SceneLightingInput::default();
        input.scene_bounds_min = [-20.0, -2.0, -20.0];
        input.scene_bounds_max = [20.0, 15.0, 20.0];
        input.local_lights.push(SceneLocalLight {
            stable_id: 101,
            position: [0.0, 4.0, 0.0],
            intensity: 0.55,
            radius: 8.5,
            color_srgb: [1.0, 0.78, 0.52],
            ..Default::default()
        });
        let cam = OrbitCamera::new_isometric();
        let mut settings = RenderSettings::default();
        settings.sun_intensity = 1.30;
        (input, cam, settings)
    }

    fn eval_step(
        tracker: &mut GiLightingTracker,
        input: &SceneLightingInput,
        cam: &OrbitCamera,
        settings: &RenderSettings,
        frame: u64,
    ) -> GiChangePlan {
        let prep = prepare_frame_lighting(input, cam, settings, 1000, frame);
        let sun_dir = settings.sun_direction();
        let sun_relight = [sun_dir.x, sun_dir.y, sun_dir.z, settings.relight_strength];
        let sun_color = [
            srgb_f32_to_linear_clamped(settings.sun_color_srgb[0]),
            srgb_f32_to_linear_clamped(settings.sun_color_srgb[1]),
            srgb_f32_to_linear_clamped(settings.sun_color_srgb[2]),
            settings.sun_intensity,
        ];
        tracker.evaluate(input, &prep, sun_relight, sun_color, (0, 0, true), false)
    }

    #[test]
    fn gi_invalidation_uniform_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<GiInvalidationUniform>(), 272);
        assert_eq!(std::mem::size_of::<GiInvalidationUniform>() % 16, 0);
    }

    #[test]
    fn gi_invalidation_ignores_out_of_scene_far_light() {
        let (mut input, cam, settings) = make_base_scene();
        input.local_lights.push(SceneLocalLight {
            stable_id: 202,
            position: [500.0, 500.0, 500.0],
            intensity: 0.55,
            radius: 8.5,
            ..Default::default()
        });
        let mut tracker = GiLightingTracker::new();
        let _init = eval_step(&mut tracker, &input, &cam, &settings, 0);

        // Micro-oscillation on far light
        input.local_lights[1].intensity = 0.5501;
        let p1 = eval_step(&mut tracker, &input, &cam, &settings, 1);
        assert_eq!(p1.severity, GiChangeSeverity::None);
        assert_eq!(p1.uniform.meta[0], GI_INVAL_MODE_NONE);
        assert_eq!(p1.uniform.meta[1], 0);

        // Huge step on far light still outside scene AABB
        input.local_lights[1].intensity = 500.0;
        let p2 = eval_step(&mut tracker, &input, &cam, &settings, 2);
        assert_eq!(p2.severity, GiChangeSeverity::None);
        assert_eq!(p2.uniform.meta[1], 0);
    }

    #[test]
    fn gi_invalidation_tiny_oscillation_silent_but_slow_ramp_converges() {
        let (mut input, cam, settings) = make_base_scene();
        let mut tracker = GiLightingTracker::new();
        let _init = eval_step(&mut tracker, &input, &cam, &settings, 0);

        // Tiny +-0.0001 oscillation stays silent
        for f in 1..20u64 {
            let phase = (f as f32) * 0.3;
            input.local_lights[0].intensity = 0.55 + 0.0001 * phase.sin();
            let p = eval_step(&mut tracker, &input, &cam, &settings, f);
            assert_eq!(p.severity, GiChangeSeverity::None);
        }

        // Slow monotonic ramp (+0.001 per frame) MUST trigger Smooth once cumulative drift crosses baseline
        let mut smooth_hits = 0u32;
        for f in 20..120u64 {
            input.local_lights[0].intensity = 0.55 + 0.001 * ((f - 19) as f32);
            let p = eval_step(&mut tracker, &input, &cam, &settings, f);
            assert_ne!(p.severity, GiChangeSeverity::Shock);
            if p.severity == GiChangeSeverity::Smooth {
                smooth_hits += 1;
                assert!(!p.is_global);
                assert!(p.has_local_dirty);
                assert!(p.uniform.spheres[0][3] > 0.0, "Smooth sphere must have positive signed_radius");
            }
        }
        assert!(smooth_hits >= 5, "Slow ramp must repeatedly trigger Smooth updates: {smooth_hits}");
    }

    #[test]
    fn gi_invalidation_candle_flicker_is_local_smooth_and_sun_off_is_global_shock() {
        let (mut input, cam, mut settings) = make_base_scene();
        let mut tracker = GiLightingTracker::new();
        let _init = eval_step(&mut tracker, &input, &cam, &settings, 0);

        // Candle +-12% modulation -> Local Smooth, never Shock or Global
        input.local_lights[0].intensity = 0.55 * 1.12;
        let p_candle = eval_step(&mut tracker, &input, &cam, &settings, 1);
        assert_eq!(p_candle.severity, GiChangeSeverity::Smooth);
        assert!(!p_candle.is_global);
        assert_eq!(p_candle.uniform.meta[1], 1);
        assert!(p_candle.uniform.spheres[0][3] > 8.5);

        // Sun OFF 1.30 -> 0.0 -> Global Shock
        settings.sun_intensity = 0.0;
        let p_sun = eval_step(&mut tracker, &input, &cam, &settings, 2);
        assert_eq!(p_sun.severity, GiChangeSeverity::Shock);
        assert!(p_sun.is_global);
        assert_eq!(p_sun.uniform.meta[0], GI_INVAL_MODE_SHOCK);
    }

    #[test]
    fn gi_invalidation_immune_to_light_array_reordering_and_covers_moved_light_old_and_new() {
        let (mut input, cam, settings) = make_base_scene();
        input.local_lights.push(SceneLocalLight {
            stable_id: 102,
            position: [5.0, 4.0, 0.0],
            intensity: 0.55,
            radius: 7.5,
            ..Default::default()
        });
        input.area_lights.push(SceneAreaLight {
            stable_id: 301,
            position: [-4.0, 3.0, 0.0],
            intensity: 2.0,
            radius: 6.0,
            ..Default::default()
        });
        let mut tracker = GiLightingTracker::new();
        let _init = eval_step(&mut tracker, &input, &cam, &settings, 0);

        // Swap order of local_lights (simulates camera-frustum sort order flip) -> must be None!
        input.local_lights.swap(0, 1);
        let p_swap = eval_step(&mut tracker, &input, &cam, &settings, 1);
        assert_eq!(p_swap.severity, GiChangeSeverity::None);

        // Teleport light 102 across the room -> Shock with 2 spheres (old & new positions)
        input.local_lights[0].position = [-12.0, 4.0, 8.0];
        let p_move = eval_step(&mut tracker, &input, &cam, &settings, 2);
        assert_eq!(p_move.severity, GiChangeSeverity::Shock);
        assert!(!p_move.is_global);
        assert_eq!(p_move.uniform.meta[1], 2);
        assert!(p_move.uniform.spheres[0][3] < 0.0);
        assert!(p_move.uniform.spheres[1][3] < 0.0);
    }
}
