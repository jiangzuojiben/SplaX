//! Dedicated Interactive 3D Elemental Reaction & Projectile Preview Viewport (`ElementReactionPreview`).
//!
//! Runs a completely isolated, zero-side-effect headless sandbox (`GameWorld` + `ElementalRuntimeState`
//! + `VfxSimulator` + `AbilitySystemComp`) inside Studio — working identically in **Edit mode** and
//! **Play mode** with zero mutation of the main scene!
//!
//! Supports two instant click-to-toggle presentation modes:
//! 1. **`PreviewViewMode::Rendered` (Default)**: Real baked 3D Gaussian Splat (`WorldBuffer`) +
//!    depth-tested volumetric `VfxSimulator` overlay splats + dynamic reaction point lighting +
//!    soft studio floor contact shadows + glowing 3D lightning arcs + HDR bloom & filmic tone mapping.
//!    Zero debug wireframe clutter — shows the rendered visual output directly!
//! 2. **`PreviewViewMode::AbstractLogic` (Click Canvas to Toggle)**: Ultra-clean minimalist technical
//!    blueprint schematic showing the exact reaction formula ribbon, abstract geometric element nodes,
//!    reaction-specific animated causal diagrams (blast shockwaves, Conduct BFS hop chains, Diffuse
//!    wind streamlines & leap arcs, Burn thermal waves, Evaporate convection, Freeze lock hexagons,
//!    Liquefy phase arrows, Sow sprout rings), and a clean non-overlapping GAS/Physics/SFX summary strip.

use crate::element_debug_panel::{
    ElementDebugActions, ElementDebugPanelState, ElementDebugSubTab, elem_color32,
    elem_short_label, reaction_short_label,
};
use crate::gizmos::Projector;
use crate::i18n::{UiLanguage, current_language, t, tf};
use crate::theme;
use egui::{
    Align2, Color32, ColorImage, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2, pos2, vec2,
};
use engine_core::camera::{OrbitCamera, ProjectionMode};
use engine_ecs::components::{Active, EffectiveActive, EntityId, Name, Transform};
use engine_ecs::registry::{ComponentRegistry, TypedComponent};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_element::{
    ElementBrushComp, ElementSkillConfig, ElementType, ElementalComp, ElementalRuntimeState,
    ElementalStepOutput, ReactionEffectDuration, ReactionKind, ReactionSpec,
    apply_element_to_entity, brush_dip, entity_world_pos, init_elemental_world_for_play,
    spawn_element_projectile_burst, step_elemental_world, trigger_reaction_preview,
};
use engine_gas::AbilitySystemComp;
use engine_runtime::host::EngineHost;
use engine_splat::sdf::SdfShape;
use engine_splat::types::{unpack_normal_anim, unpack_rgb_ramp};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_vfs::Vfs;
use engine_vfx::VfxSimulator;
use glam::{Mat4, Vec3, Vec4};
use std::collections::HashMap;
use std::sync::Arc;

/// Lightweight non-GPU view borrowed from `EngineHost` so the preview sandbox can be
/// rendered and tested identically with or without a live GPU device.
#[derive(Copy, Clone)]
pub struct ElementPreviewHostView<'a> {
    pub vfx: &'a VfxSimulator,
    pub vfs: Option<&'a dyn Vfs>,
}

impl<'a> ElementPreviewHostView<'a> {
    pub fn from_host(host: &'a EngineHost) -> Self {
        Self {
            vfx: &host.vfx,
            vfs: Some(host.project.vfs.as_ref()),
        }
    }
}

const DEFAULT_LOOP_INTERVAL_SEC: f32 = 3.2;
const MAX_BAKED_PREVIEW_SPLATS: usize = 7_500;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PreviewSubject {
    Reaction(ReactionKind),
    Projectile(ElementType),
}

/// Visual presentation mode of the Element Reaction Preview viewport.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PreviewViewMode {
    /// Default: clean rendered 3DGS splat + volumetric VFX + dynamic lighting + HDR bloom view.
    #[default]
    Rendered,
    /// Click-to-toggle: minimalist abstract logic blueprint schematic.
    AbstractLogic,
}

impl PreviewViewMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::Rendered => Self::AbstractLogic,
            Self::AbstractLogic => Self::Rendered,
        }
    }
}

#[derive(Clone, Debug)]
struct ExpandingRing {
    center: Vec3,
    max_radius: f32,
    age: f32,
    ttl: f32,
    color: [u8; 3],
    filled: bool,
}

#[derive(Clone, Debug)]
struct FloatingPopup {
    pos: Vec3,
    text: String,
    color: Color32,
    age: f32,
    ttl: f32,
}

#[derive(Clone, Debug)]
struct PulseBadge {
    label: String,
    color: Color32,
    remaining_sec: f32,
}

#[derive(Clone, Copy, Debug)]
struct BakedSplatPt {
    pos: Vec3,
    normal: Vec3,
    rgb: [f32; 3],
    radius: f32,
    emissive: f32,
}

/// Self-contained 3D sandbox state for previewing elemental reactions & projectiles live.
pub struct ElementReactionPreview {
    world: GameWorld,
    elem_state: ElementalRuntimeState,
    vfx: VfxSimulator,
    camera: OrbitCamera,
    camera_shake: Option<(f32, f32, f32, f32)>,
    pub subject: PreviewSubject,
    pub view_mode: PreviewViewMode,
    pub auto_loop: bool,
    pub paused: bool,
    pub auto_orbit: bool,
    pub time_scale: f32,
    pub audition_audio: bool,
    pub show_gas_hud: bool,
    pub show_radius_guides: bool,
    pub popout_open: bool,
    pub embedded_open: bool,
    elapsed_cycle: f32,
    total_sim_time: f32,
    initialized: bool,
    pending_explicit_replay: bool,
    last_config_hash: u64,
    last_subject: Option<PreviewSubject>,
    prev_hp_map: HashMap<EntityId, f32>,
    rings: Vec<ExpandingRing>,
    popups: Vec<FloatingPopup>,
    pulse_badges: Vec<PulseBadge>,
    last_presentation_summary: String,
    last_spec: ReactionSpec,
    stage_wind_dir: Option<Vec3>,
    stage_blast_radius: f32,
    stage_aoe_radius: f32,
    stage_wind_radius: f32,
    // Cached baked 3DGS geometry splats + offscreen rendered texture for `PreviewViewMode::Rendered`
    baked_splats: Vec<BakedSplatPt>,
    baked_world_fingerprint: u64,
    render_tex: Option<TextureHandle>,
    hdr_buf: Vec<[f32; 3]>,
    bloom_buf: Vec<[f32; 3]>,
    z_buf: Vec<f32>,
}

impl std::fmt::Debug for ElementReactionPreview {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ElementReactionPreview")
            .field("subject", &self.subject)
            .field("view_mode", &self.view_mode)
            .field("popout_open", &self.popout_open)
            .field("paused", &self.paused)
            .finish()
    }
}

impl Clone for ElementReactionPreview {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl Default for ElementReactionPreview {
    fn default() -> Self {
        Self::new()
    }
}

impl ElementReactionPreview {
    pub fn new() -> Self {
        let mut cam = OrbitCamera::new_isometric();
        cam.projection = ProjectionMode::Perspective;
        cam.target = Vec3::new(0.0, 0.55, 0.0);
        cam.distance = 6.0;
        cam.yaw = 0.52;
        cam.pitch = 0.40;
        cam.fov_y_deg = 42.0;

        Self {
            world: build_sandbox_world(),
            elem_state: ElementalRuntimeState::new(),
            vfx: VfxSimulator::default(),
            camera: cam,
            camera_shake: None,
            subject: PreviewSubject::Reaction(ReactionKind::Explode),
            view_mode: PreviewViewMode::Rendered,
            auto_loop: true,
            paused: false,
            auto_orbit: false,
            time_scale: 1.0,
            audition_audio: true,
            show_gas_hud: true,
            show_radius_guides: true,
            popout_open: false,
            embedded_open: true,
            elapsed_cycle: 0.0,
            total_sim_time: 0.0,
            initialized: false,
            pending_explicit_replay: false,
            last_config_hash: 0,
            last_subject: None,
            prev_hp_map: HashMap::new(),
            rings: Vec::new(),
            popups: Vec::new(),
            pulse_badges: Vec::new(),
            last_presentation_summary: String::new(),
            last_spec: ReactionSpec::default_for(ReactionKind::Explode),
            stage_wind_dir: None,
            stage_blast_radius: 0.0,
            stage_aoe_radius: 0.0,
            stage_wind_radius: 0.0,
            baked_splats: Vec::new(),
            baked_world_fingerprint: 0,
            render_tex: None,
            hdr_buf: Vec::new(),
            bloom_buf: Vec::new(),
            z_buf: Vec::new(),
        }
    }

    /// Schedule an explicit sandbox replay (with SFX audition) on the next frame.
    /// Called safely by the Workbench's "▶ Preview FX & GAS" button without touching the main scene.
    pub fn request_explicit_replay(&mut self) {
        self.pending_explicit_replay = true;
    }

    /// Force the preview sandbox to reload refreshed project VFX recipes/configs cleanly on next draw
    /// without firing unsolicited audio.
    pub fn invalidate_for_refresh(&mut self) {
        self.vfx.recipes.clear();
        self.vfx.systems.clear();
        self.initialized = false;
        self.baked_world_fingerprint = 0;
    }

    pub fn reset_camera(&mut self) {
        self.camera.target = Vec3::new(0.0, 0.55, 0.0);
        self.camera.distance = 6.0;
        self.camera.yaw = 0.52;
        self.camera.pitch = 0.40;
    }

    /// Force an immediate rebuild & replay of the current reaction or projectile sandbox stage.
    pub fn replay(
        &mut self,
        host: &EngineHost,
        cfg: &ElementSkillConfig,
        actions: &mut ElementDebugActions,
    ) {
        self.replay_with_view(ElementPreviewHostView::from_host(host), cfg, actions);
    }

    pub fn replay_with_view(
        &mut self,
        view: ElementPreviewHostView<'_>,
        cfg: &ElementSkillConfig,
        actions: &mut ElementDebugActions,
    ) {
        self.setup_and_fire(view, cfg, actions, true);
    }

    /// Synchronize sandbox subject & config, advance simulation by `dt`, and trigger auto-loop.
    pub fn sync_and_step(
        &mut self,
        host: &EngineHost,
        cfg: &ElementSkillConfig,
        desired_subject: PreviewSubject,
        dt: f32,
        actions: &mut ElementDebugActions,
    ) {
        self.sync_and_step_with_view(
            ElementPreviewHostView::from_host(host),
            cfg,
            desired_subject,
            dt,
            actions,
        );
    }

    pub fn sync_and_step_with_view(
        &mut self,
        view: ElementPreviewHostView<'_>,
        cfg: &ElementSkillConfig,
        desired_subject: PreviewSubject,
        dt: f32,
        actions: &mut ElementDebugActions,
    ) {
        let cfg_hash = hash_skill_config(cfg);
        let subject_changed = self.initialized && self.last_subject != Some(desired_subject);
        let explicit = std::mem::take(&mut self.pending_explicit_replay);
        let needs_rebuild = !self.initialized
            || explicit
            || self.last_subject != Some(desired_subject)
            || self.last_config_hash != cfg_hash;

        self.subject = desired_subject;
        if needs_rebuild {
            self.last_config_hash = cfg_hash;
            self.last_subject = Some(desired_subject);
            // Audition sound on explicit replay or when user actively switches to another reaction;
            // keep initial silent boot frame quiet so opening the panel never startles the user.
            let allow_audio = explicit || subject_changed;
            self.setup_and_fire(view, cfg, actions, allow_audio);
            return;
        }

        if self.paused {
            return;
        }

        let eff_dt = (dt * self.time_scale.clamp(0.1, 2.0)).clamp(0.0, 0.05);
        if eff_dt <= 1e-6 {
            return;
        }

        self.elapsed_cycle += eff_dt;
        self.total_sim_time += eff_dt;

        if self.auto_orbit {
            self.camera.yaw += eff_dt * 0.42;
        }

        if let Some((amp, mut rem, dur, freq)) = self.camera_shake {
            rem -= eff_dt;
            self.camera_shake = if rem > 1e-4 {
                Some((amp, rem, dur, freq))
            } else {
                None
            };
        }

        // Advance elemental sandbox (projectiles, dip orbs, burn ticks, wind sway, steam rise)
        let global_wind = self
            .stage_wind_dir
            .map(|d| d * 2.2)
            .unwrap_or(Vec3::ZERO);
        let elem_out = step_elemental_world(
            &mut self.world,
            &mut self.elem_state,
            eff_dt,
            global_wind,
            sandbox_raycast,
        );
        self.consume_elemental_output(view, elem_out, actions, false);

        // Advance GAS ticks on every entity with AbilitySystemComp (DoT / HoT / duration expiry!)
        let ids: Vec<EntityId> = self.world.entity_ids().to_vec();
        for id in ids {
            if let Some(mut asc) = self.world.get_comp_mut::<AbilitySystemComp>(id) {
                let _ = asc.tick(eff_dt, id.0);
            }
        }
        self.detect_hp_popups();

        // Advance real VfxSimulator with floor bounce at y = 0
        self.vfx.step(eff_dt, |p| {
            if p.y <= 0.02 {
                Some((0.02, Vec3::Y))
            } else {
                None
            }
        });

        // Advance expanding rings, floating popups, and telemetry pulse badges
        self.rings.retain_mut(|r| {
            r.age += eff_dt;
            r.age < r.ttl
        });
        self.popups.retain_mut(|p| {
            p.age += eff_dt;
            p.pos.y += eff_dt * 0.65;
            p.age < p.ttl
        });
        self.pulse_badges.retain_mut(|b| {
            b.remaining_sec -= eff_dt;
            b.remaining_sec > 0.0
        });

        // Auto-loop cycle (visual loop without spamming speakers repeatedly)
        let cycle_len = match self.subject {
            PreviewSubject::Reaction(ReactionKind::BurnLevel1 | ReactionKind::BurnLevel2) => 4.2,
            PreviewSubject::Reaction(ReactionKind::Diffuse) => 3.6,
            PreviewSubject::Projectile(_) => 2.6,
            _ => DEFAULT_LOOP_INTERVAL_SEC,
        };
        if self.auto_loop && self.elapsed_cycle >= cycle_len {
            self.setup_and_fire(view, cfg, actions, false);
        }
    }

    fn setup_and_fire(
        &mut self,
        view: ElementPreviewHostView<'_>,
        cfg: &ElementSkillConfig,
        actions: &mut ElementDebugActions,
        allow_audio: bool,
    ) {
        self.world = build_sandbox_world();
        self.elem_state.clear();
        self.vfx.reset_runtime();
        self.rings.clear();
        self.popups.clear();
        self.pulse_badges.clear();
        self.prev_hp_map.clear();
        self.camera_shake = None;
        self.elapsed_cycle = 0.0;
        self.last_presentation_summary.clear();
        self.stage_wind_dir = None;
        self.stage_blast_radius = 0.0;
        self.stage_aoe_radius = 0.0;
        self.stage_wind_radius = 0.0;
        self.baked_world_fingerprint = 0;
        self.initialized = true;

        // Preload any custom VFX recipes already registered on the main host
        for (name, rec) in &view.vfx.recipes {
            if !self.vfx.recipes.contains_key(name) {
                self.vfx.recipes.insert(name.clone(), rec.clone());
            }
        }
        for (name, sys) in &view.vfx.systems {
            if !self.vfx.systems.contains_key(name) {
                self.vfx.systems.insert(name.clone(), sys.clone());
            }
        }

        let mut out = ElementalStepOutput::default();
        match self.subject {
            PreviewSubject::Reaction(kind) => {
                let spec = cfg.reaction_spec(kind);
                let rad_mul = spec.radius_mul.clamp(0.1, 5.0);
                self.last_spec = spec.clone();
                self.stage_blast_radius = if spec.blast_strength > 1e-3 {
                    (spec.blast_radius * rad_mul).clamp(0.4, 8.0)
                } else {
                    0.0
                };
                self.stage_aoe_radius = if spec.gas_effect_enabled && spec.gas_apply_aoe {
                    (spec.gas_aoe_radius * rad_mul).clamp(0.4, 8.0)
                } else {
                    0.0
                };
                self.stage_wind_radius = if spec.wind_impulse_strength > 1e-3 {
                    (spec.wind_impulse_radius * rad_mul).clamp(0.5, 8.0)
                } else {
                    0.0
                };

                self.build_reaction_stage(kind, cfg, &mut out);
            }
            PreviewSubject::Projectile(elem) => {
                self.last_spec = ReactionSpec::default_for(ReactionKind::None);
                self.build_projectile_stage(elem, cfg, &mut out);
            }
        }

        self.consume_elemental_output(view, out, actions, allow_audio);
        self.detect_hp_popups();
        self.ensure_baked_splats_fresh();
    }

    fn build_reaction_stage(
        &mut self,
        kind: ReactionKind,
        cfg: &ElementSkillConfig,
        out: &mut ElementalStepOutput,
    ) {
        let mut trigger_pair: Option<(EntityId, ElementType, Option<EntityId>, Option<Vec3>)> = None;

        match kind {
            ReactionKind::Explode => {
                let core = self.spawn_stage_entity(
                    "FireCore",
                    Vec3::new(0.0, 0.45, 0.0),
                    SdfShape::Sphere { radius: 0.48 },
                    ElementalComp::preset(ElementType::Fire).with_solidified(true),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                let _crate_a = self.spawn_stage_entity(
                    "DryGrass",
                    Vec3::new(-1.35, 0.38, 0.45),
                    SdfShape::Cone {
                        radius: 0.34,
                        height: 0.65,
                    },
                    ElementalComp::preset(ElementType::Grass),
                    None,
                );
                let _dummy = self.spawn_stage_entity(
                    "CombatDummy",
                    Vec3::new(1.85, 0.52, -0.25),
                    SdfShape::Capsule {
                        radius: 0.28,
                        half_height: 0.35,
                    },
                    ElementalComp::preset(ElementType::Earth).with_solidified(true),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                trigger_pair = Some((core, ElementType::Lightning, None, None));
            }
            ReactionKind::Conduct => {
                let p1 = self.spawn_stage_entity(
                    "WaterPool_A",
                    Vec3::new(-1.7, 0.12, 0.15),
                    SdfShape::Cylinder {
                        radius: 0.62,
                        half_height: 0.10,
                    },
                    ElementalComp::preset(ElementType::Water),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                let _p2 = self.spawn_stage_entity(
                    "WaterPool_B",
                    Vec3::new(0.0, 0.12, -0.25),
                    SdfShape::Cylinder {
                        radius: 0.62,
                        half_height: 0.10,
                    },
                    ElementalComp::preset(ElementType::Water),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                let _p3 = self.spawn_stage_entity(
                    "WaterPool_C",
                    Vec3::new(1.7, 0.12, 0.25),
                    SdfShape::Cylinder {
                        radius: 0.62,
                        half_height: 0.10,
                    },
                    ElementalComp::preset(ElementType::Water),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                trigger_pair = Some((p1, ElementType::Lightning, None, None));
            }
            ReactionKind::Diffuse => {
                self.stage_wind_dir = Some(Vec3::X);
                let brazier = self.spawn_stage_entity(
                    "Brazier",
                    Vec3::new(-1.6, 0.42, 0.0),
                    SdfShape::Sphere { radius: 0.44 },
                    ElementalComp::preset(ElementType::Fire).with_solidified(true),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                let _far_grass = self.spawn_stage_entity(
                    "DownwindGrass",
                    Vec3::new(1.75, 0.35, 0.0),
                    SdfShape::Cone {
                        radius: 0.42,
                        height: 0.72,
                    },
                    ElementalComp::preset(ElementType::Grass),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                trigger_pair = Some((brazier, ElementType::Wind, None, Some(Vec3::X)));
            }
            ReactionKind::BurnLevel1 => {
                let g1 = self.spawn_stage_entity(
                    "DryGrass_A",
                    Vec3::new(-0.55, 0.35, 0.0),
                    SdfShape::Cone {
                        radius: 0.42,
                        height: 0.72,
                    },
                    ElementalComp::preset(ElementType::Grass),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                let _g2 = self.spawn_stage_entity(
                    "DryGrass_B",
                    Vec3::new(0.65, 0.35, 0.15),
                    SdfShape::Cone {
                        radius: 0.38,
                        height: 0.66,
                    },
                    ElementalComp::preset(ElementType::Grass),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                trigger_pair = Some((g1, ElementType::Fire, None, None));
            }
            ReactionKind::BurnLevel2 => {
                let fire = self.spawn_stage_entity(
                    "Bonfire",
                    Vec3::new(-0.4, 0.42, 0.0),
                    SdfShape::Sphere { radius: 0.46 },
                    ElementalComp::preset(ElementType::Fire).with_solidified(true),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                let _grass = self.spawn_stage_entity(
                    "NearbyBrush",
                    Vec3::new(0.95, 0.35, 0.1),
                    SdfShape::Cone {
                        radius: 0.38,
                        height: 0.66,
                    },
                    ElementalComp::preset(ElementType::Grass),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                trigger_pair = Some((fire, ElementType::Grass, None, None));
            }
            ReactionKind::Evaporate => {
                let pool = self.spawn_stage_entity(
                    "WaterPool",
                    Vec3::new(0.0, 0.12, 0.0),
                    SdfShape::Cylinder {
                        radius: 0.92,
                        half_height: 0.10,
                    },
                    ElementalComp::preset(ElementType::Water),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                trigger_pair = Some((pool, ElementType::Fire, None, None));
            }
            ReactionKind::Extinguish => {
                let camp = self.spawn_stage_entity(
                    "Campfire",
                    Vec3::new(0.0, 0.42, 0.0),
                    SdfShape::Sphere { radius: 0.48 },
                    ElementalComp::preset(ElementType::Fire),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                trigger_pair = Some((camp, ElementType::Water, None, None));
            }
            ReactionKind::Frost => {
                let rock = self.spawn_stage_entity(
                    "StoneGolem",
                    Vec3::new(0.0, 0.48, 0.0),
                    SdfShape::RoundBox {
                        half_extents: [0.55, 0.45, 0.55],
                        radius: 0.08,
                    },
                    ElementalComp::preset(ElementType::Earth),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                trigger_pair = Some((rock, ElementType::Ice, None, None));
            }
            ReactionKind::Freeze => {
                let ice = self.spawn_stage_entity(
                    "IceCrystal",
                    Vec3::new(-0.45, 0.42, 0.0),
                    SdfShape::HexPrism {
                        radius: 0.42,
                        half_height: 0.44,
                    },
                    ElementalComp::preset(ElementType::Ice),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                let water_src = self.spawn_stage_entity(
                    "WaterBlob",
                    Vec3::new(0.65, 0.25, 0.0),
                    SdfShape::Cylinder {
                        radius: 0.56,
                        half_height: 0.16,
                    },
                    ElementalComp::preset(ElementType::Water),
                    None,
                );
                trigger_pair = Some((ice, ElementType::Water, Some(water_src), None));
            }
            ReactionKind::Liquefy => {
                let ice = self.spawn_stage_entity(
                    "IceBlock",
                    Vec3::new(0.0, 0.45, 0.0),
                    SdfShape::RoundBox {
                        half_extents: [0.50, 0.44, 0.50],
                        radius: 0.06,
                    },
                    ElementalComp::preset(ElementType::Ice),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                trigger_pair = Some((ice, ElementType::Fire, None, None));
            }
            ReactionKind::LiquefyAndExtinguish => {
                let flame = self.spawn_stage_entity(
                    "FlameOrb",
                    Vec3::new(-0.4, 0.42, 0.0),
                    SdfShape::Sphere { radius: 0.45 },
                    ElementalComp::preset(ElementType::Fire),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                let ice_src = self.spawn_stage_entity(
                    "IceShard",
                    Vec3::new(0.65, 0.40, 0.0),
                    SdfShape::HexPrism {
                        radius: 0.38,
                        half_height: 0.40,
                    },
                    ElementalComp::preset(ElementType::Ice),
                    None,
                );
                trigger_pair = Some((flame, ElementType::Ice, Some(ice_src), None));
            }
            ReactionKind::Flourish => {
                let mut asc = AbilitySystemComp::combat_starter(100.0, 50.0, 10.0);
                asc.attributes.set_base("Health", 62.0);
                asc.attributes.sync_current_to_base();
                let grass = self.spawn_stage_entity(
                    "MeadowGrass",
                    Vec3::new(0.0, 0.36, 0.0),
                    SdfShape::Cone {
                        radius: 0.48,
                        height: 0.78,
                    },
                    ElementalComp::preset(ElementType::Grass),
                    Some(asc),
                );
                trigger_pair = Some((grass, ElementType::Water, None, None));
            }
            ReactionKind::Sow => {
                let soil = self.spawn_stage_entity(
                    "FertileSoil",
                    Vec3::new(0.0, 0.16, 0.0),
                    SdfShape::RoundBox {
                        half_extents: [1.15, 0.14, 1.15],
                        radius: 0.05,
                    },
                    ElementalComp::preset(ElementType::Earth),
                    Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
                );
                trigger_pair = Some((soil, ElementType::Grass, None, None));
            }
            ReactionKind::None => {}
        }

        init_elemental_world_for_play(&mut self.world, &mut self.elem_state);
        self.elem_state.skill_config = cfg.clone();
        self.snapshot_initial_hp();

        if let Some((target, applied, src, wind)) = trigger_pair {
            let fired = apply_element_to_entity(
                &mut self.world,
                &mut self.elem_state,
                target,
                applied,
                None,
                src,
                wind,
                out,
            );
            // If user remapped or disabled the canonical matrix pair, still preview `kind`'s spec directly!
            if fired != kind {
                let wp = entity_world_pos(&self.world, target);
                trigger_reaction_preview(
                    &mut self.world,
                    &mut self.elem_state,
                    kind,
                    Some(target),
                    wp,
                    out,
                );
            }
        }
    }

    fn build_projectile_stage(
        &mut self,
        elem: ElementType,
        cfg: &ElementSkillConfig,
        out: &mut ElementalStepOutput,
    ) {
        let caster = self.world.spawn_blueprint(
            EntityBlueprint {
                name: "BrushCaster".into(),
                active: true,
                transform: Transform {
                    pos: [-2.2, 0.55, 0.0],
                    ..Default::default()
                },
                ..Default::default()
            }
            .with_comp(
                "sdf",
                &ProceduralSdfComp {
                    shape: SdfShape::Capsule {
                        radius: 0.24,
                        half_height: 0.34,
                    },
                    ..Default::default()
                },
            )
            .with_comp(
                "material",
                &PixelMaterialComp {
                    color: elem.color_rgb(),
                    tint_override: true,
                    emissive_color: elem.color_f32(),
                    emissive_intensity: 0.55,
                    ..Default::default()
                },
            )
            .with_comp("element_brush", &ElementBrushComp::default())
            .with_comp("ability_system", &AbilitySystemComp::default()),
        );

        let dip_src = self.spawn_stage_entity(
            "DipSource",
            Vec3::new(-2.1, 0.28, 1.15),
            SdfShape::Sphere { radius: 0.28 },
            ElementalComp::preset(elem)
                .with_wind_carrier(true)
                .with_solidified(true),
            None,
        );

        let target_elem = match elem {
            ElementType::Fire => ElementType::Grass,
            ElementType::Water => ElementType::Fire,
            ElementType::Lightning => ElementType::Water,
            ElementType::Ice => ElementType::Earth,
            ElementType::Wind => ElementType::Fire,
            ElementType::Grass => ElementType::Earth,
            ElementType::Earth => ElementType::Fire,
            ElementType::Default => ElementType::Earth,
        };
        let _target = self.spawn_stage_entity(
            "TargetDummy",
            Vec3::new(2.0, 0.48, 0.0),
            SdfShape::RoundBox {
                half_extents: [0.52, 0.52, 0.52],
                radius: 0.08,
            },
            ElementalComp::preset(target_elem).with_solidified(true),
            Some(AbilitySystemComp::combat_starter(100.0, 50.0, 10.0)),
        );

        init_elemental_world_for_play(&mut self.world, &mut self.elem_state);
        self.elem_state.skill_config = cfg.clone();
        self.snapshot_initial_hp();

        let _ = brush_dip(
            &mut self.world,
            &mut self.elem_state,
            caster,
            dip_src,
            None,
            out,
        );

        let origin = Vec3::new(-1.85, 0.78, 0.0);
        let dir = Vec3::new(1.0, 0.22, 0.0).normalize();
        spawn_element_projectile_burst(
            &mut self.world,
            &mut self.elem_state,
            Some(caster),
            elem,
            origin,
            dir,
            7.2,
            5.8,
            0.26,
            5,
            8.0,
            if elem == ElementType::Wind {
                Some(Vec3::X)
            } else {
                None
            },
            false,
            out,
        );
    }

    fn spawn_stage_entity(
        &mut self,
        name: &str,
        pos: Vec3,
        shape: SdfShape,
        comp: ElementalComp,
        asc: Option<AbilitySystemComp>,
    ) -> EntityId {
        let mat = PixelMaterialComp {
            color: comp.primary.color_rgb(),
            tint_override: true,
            emissive_color: comp.primary.color_f32(),
            emissive_intensity: comp.primary.default_emissive_intensity(),
            ..Default::default()
        };
        let mut bp = EntityBlueprint {
            name: name.into(),
            active: true,
            transform: Transform {
                pos: pos.to_array(),
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("sdf", &ProceduralSdfComp { shape, ..Default::default() })
        .with_comp("material", &mat)
        .with_comp("elemental", &comp);
        if let Some(a) = asc {
            bp = bp.with_comp("ability_system", &a);
        }
        self.world.spawn_blueprint(bp)
    }

    fn snapshot_initial_hp(&mut self) {
        self.prev_hp_map.clear();
        for &id in self.world.entity_ids() {
            if let Some(asc) = self.world.get_comp::<AbilitySystemComp>(id) {
                if let Some(hp) = asc.attributes.get_current("Health") {
                    self.prev_hp_map.insert(id, hp);
                }
            }
        }
    }

    fn detect_hp_popups(&mut self) {
        for &id in self.world.entity_ids() {
            let Some(asc) = self.world.get_comp::<AbilitySystemComp>(id) else {
                continue;
            };
            let Some(cur_hp) = asc.attributes.get_current("Health") else {
                continue;
            };
            let prev = self.prev_hp_map.insert(id, cur_hp).unwrap_or(cur_hp);
            let delta = cur_hp - prev;
            if delta.abs() > 0.25 {
                let pos = entity_world_pos(&self.world, id) + Vec3::new(0.0, 0.95, 0.0);
                let (text, color) = if delta < 0.0 {
                    (format!("{delta:.0}"), Color32::from_rgb(255, 102, 102))
                } else {
                    (format!("+{delta:.0}"), Color32::from_rgb(104, 242, 148))
                };
                self.popups.push(FloatingPopup {
                    pos,
                    text,
                    color,
                    age: 0.0,
                    ttl: 1.25,
                });
            }
        }
    }

    fn consume_elemental_output(
        &mut self,
        view: ElementPreviewHostView<'_>,
        elem_out: ElementalStepOutput,
        actions: &mut ElementDebugActions,
        allow_audio: bool,
    ) {
        for rec in &elem_out.reactions {
            if !rec.presentation_summary.is_empty() {
                self.last_presentation_summary = rec.presentation_summary.clone();
            }
        }

        // 1. VFX Recipes (loading custom VFS recipe if needed)
        for cue in &elem_out.vfx_cues {
            let recipe = cue.recipe.trim();
            if recipe.is_empty() {
                continue;
            }
            if self.vfx.resolve_recipe(recipe).is_none() && !self.vfx.systems.contains_key(recipe) {
                if let Some(vfs) = view.vfs {
                    if let Ok(src) = vfs.read_res_string(recipe) {
                        if let Ok(parsed) = engine_vfx::VfxRecipeAsset::from_ron(&src) {
                            self.vfx.recipes.insert(recipe.to_string(), parsed);
                        } else if let Ok(sys) = engine_vfx::VfxSystemAsset::from_ron(&src) {
                            self.vfx.systems.insert(recipe.to_string(), sys);
                        }
                    }
                }
            }
            let pos = Vec3::from_array(cue.pos);
            let nrm = Vec3::from_array(cue.normal);
            if self
                .vfx
                .spawn_recipe(recipe, None, pos, nrm, cue.scale)
                .is_none()
            {
                let _ = self.vfx.spawn_system(recipe, None, pos, nrm, cue.scale);
            }
        }

        // 2. 3D Jagged Lightning Arcs
        for arc in &elem_out.lightning_arcs {
            self.vfx.spawn_lightning_bolt(
                Vec3::from_array(arc.start),
                Vec3::from_array(arc.end),
                arc.ttl.max(0.32),
                arc.jitter,
            );
        }

        // 3. Bouncing Micro-Debris
        for (bi, burst) in elem_out.debris_bursts.iter().enumerate() {
            let center = Vec3::from_array(burst.pos);
            let count = burst.count.min(48) as usize;
            for i in 0..count {
                let ang = (i as f32) * 2.399_963_2 + (bi as f32) * 1.13 + self.total_sim_time;
                let elev = 0.50 + 0.45 * ((i % 4) as f32 / 3.0);
                let spd = burst.speed * (0.65 + 0.55 * ((i % 5) as f32 / 4.0));
                let vel = Vec3::new(ang.cos() * spd, elev * spd, ang.sin() * spd);
                self.vfx
                    .spawn_micro_debris(center, vel, burst.color, burst.size);
            }
        }

        // 4. Physical Sparks -> glowing ember debris in preview
        for spark in &elem_out.spark_emits {
            let c = Vec3::from_array(spark.pos);
            let col = if spark.burn_level >= 2 {
                [255, 196, 86]
            } else {
                [255, 118, 42]
            };
            for i in 0..spark.count.min(18) {
                let ang = (i as f32) * 2.1 + self.total_sim_time * 3.7;
                let vel = Vec3::new(ang.cos() * 1.8, 3.2 + (i % 3) as f32 * 0.9, ang.sin() * 1.8);
                self.vfx.spawn_micro_debris(c, vel, col, 0.065);
            }
        }

        // 5. Expanding Shockwave / Water Ripple / Wind Burst Rings
        for blast in &elem_out.blast_impulses {
            self.rings.push(ExpandingRing {
                center: Vec3::from_array(blast.center),
                max_radius: blast.radius.clamp(0.6, 8.0),
                age: 0.0,
                ttl: 0.65,
                color: [255, 112, 72],
                filled: true,
            });
        }
        for splash in &elem_out.water_splashes {
            self.rings.push(ExpandingRing {
                center: Vec3::from_array(splash.pos),
                max_radius: (splash.radius * 1.6).clamp(0.6, 5.0),
                age: 0.0,
                ttl: 0.85,
                color: [72, 196, 255],
                filled: false,
            });
        }
        for wind in &elem_out.wind_impulses {
            self.rings.push(ExpandingRing {
                center: Vec3::from_array(wind.center),
                max_radius: wind.radius.clamp(0.8, 7.0),
                age: 0.0,
                ttl: 0.75,
                color: [128, 242, 206],
                filled: false,
            });
        }

        // 6. Preview Camera Shake
        for sh in &elem_out.camera_shakes {
            let replace = match self.camera_shake {
                None => true,
                Some((cur, rem, _, _)) => sh.amplitude >= cur || rem <= 0.02,
            };
            if replace {
                self.camera_shake = Some((sh.amplitude, sh.duration, sh.duration, sh.frequency));
            }
            self.pulse_badges.push(PulseBadge {
                label: format!("CAM {:.2}", sh.amplitude),
                color: Color32::from_rgb(255, 132, 148),
                remaining_sec: sh.duration.max(0.9),
            });
        }

        // 7. Audio Audition & Telemetry Badge
        for ac in &elem_out.audio_cues {
            let lbl = if !ac.event.is_empty() {
                ac.event.clone()
            } else {
                ac.file.clone()
            };
            self.pulse_badges.push(PulseBadge {
                label: format!("SFX: {lbl}"),
                color: Color32::from_rgb(218, 158, 255),
                remaining_sec: 1.4,
            });
            if allow_audio && self.audition_audio {
                actions.audition_audio = Some((ac.event.clone(), ac.file.clone(), ac.volume));
            }
        }

        // 8. Gamepad Rumble Telemetry Badge
        for r in &elem_out.rumbles {
            self.pulse_badges.push(PulseBadge {
                label: format!("RUMBLE {:.1}/{:.1}", r.low, r.high),
                color: Color32::from_rgb(245, 200, 96),
                remaining_sec: r.duration.max(0.9),
            });
        }

        // 9. Script Hook Telemetry Badge
        for cue in &elem_out.gas_cues {
            if let Some(hook) = cue.payload.get("script_hook").and_then(|v| v.as_str()) {
                if !hook.is_empty() {
                    self.pulse_badges.push(PulseBadge {
                        label: format!("HOOK: {hook}"),
                        color: Color32::from_rgb(122, 238, 178),
                        remaining_sec: 1.4,
                    });
                }
            }
        }
    }

    /// Re-bake real 3DGS splats (`WorldBuffer`) from the isolated preview `GameWorld` whenever
    /// entities spawn, despawn, move, or change material color/emissive.
    fn ensure_baked_splats_fresh(&mut self) {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.world.metadata_version().hash(&mut h);
        for &id in self.world.entity_ids() {
            id.0.hash(&mut h);
            let active = self
                .world
                .get_comp::<EffectiveActive>(id)
                .map(|a| a.0)
                .unwrap_or_else(|| {
                    self.world.get_comp::<Active>(id).map(|a| a.0).unwrap_or(true)
                });
            active.hash(&mut h);
            if active {
                let p = entity_world_pos(&self.world, id);
                ((p.x * 40.0).round() as i32).hash(&mut h);
                ((p.y * 40.0).round() as i32).hash(&mut h);
                ((p.z * 40.0).round() as i32).hash(&mut h);
                if let Some(m) = self.world.get_comp::<PixelMaterialComp>(id) {
                    m.color.hash(&mut h);
                    ((m.emissive_intensity * 20.0).round() as i32).hash(&mut h);
                }
                if let Some(e) = self.world.get_comp::<ElementalComp>(id) {
                    e.effective_burn_level().hash(&mut h);
                    e.secondary.hash(&mut h);
                }
            }
        }
        let fp = h.finish();
        if fp == self.baked_world_fingerprint && !self.baked_splats.is_empty() {
            return;
        }
        self.baked_world_fingerprint = fp;
        self.baked_splats.clear();

        // Collect per-entity emissive hints so glowing elemental entities radiate HDR bloom
        let mut emissive_centers: Vec<(Vec3, f32, f32)> = Vec::new();
        for &id in self.world.entity_ids() {
            let active = self
                .world
                .get_comp::<EffectiveActive>(id)
                .map(|a| a.0)
                .unwrap_or(true);
            if !active {
                continue;
            }
            let pos = entity_world_pos(&self.world, id);
            let mut em = self
                .world
                .get_comp::<PixelMaterialComp>(id)
                .map(|m| m.emissive_intensity)
                .unwrap_or(0.0);
            if let Some(el) = self.world.get_comp::<ElementalComp>(id) {
                let bl = el.effective_burn_level();
                if bl >= 2 {
                    em = em.max(1.85);
                } else if bl == 1 {
                    em = em.max(1.15);
                } else if el.flourishing_remaining_sec > 0.0 {
                    em = em.max(1.20);
                } else if el.secondary == Some(ElementType::Lightning) {
                    em = em.max(1.45);
                }
            }
            if em > 0.05 {
                emissive_centers.push((pos, 0.85, em));
            }
        }

        let wb = engine_scene::scene_doc::bake_world(&self.world, Some(0.072));
        let total = wb.splats.len();
        let stride = (total / MAX_BAKED_PREVIEW_SPLATS).max(1);
        self.baked_splats
            .reserve(total.min(MAX_BAKED_PREVIEW_SPLATS));

        for (idx, s) in wb.splats.iter().enumerate() {
            if idx % stride != 0 {
                continue;
            }
            let p = s.position();
            if !p.is_finite() {
                continue;
            }
            let (rgb_u8, _) = unpack_rgb_ramp(s.cov0_color[3]);
            let (normal, _) = unpack_normal_anim(s.anim_extra[3]);
            let n = if normal.length_squared() > 1e-4 {
                normal.normalize()
            } else {
                Vec3::Y
            };
            let cov = s.cov3d();
            let trace = (cov[0] + cov[3] + cov[5]).max(1e-6);
            let radius = (trace / 3.0).sqrt().clamp(0.032, 0.28);

            let mut emissive = 0.0_f32;
            for &(ep, er, ei) in &emissive_centers {
                if p.distance_squared(ep) <= er * er {
                    emissive = emissive.max(ei);
                }
            }
            self.baked_splats.push(BakedSplatPt {
                pos: p,
                normal: n,
                rgb: [
                    (rgb_u8[0] as f32 / 255.0).powf(2.0),
                    (rgb_u8[1] as f32 / 255.0).powf(2.0),
                    (rgb_u8[2] as f32 / 255.0).powf(2.0),
                ],
                radius,
                emissive,
            });
        }
    }

    /// Draw the interactive 3D preview toolbar + dual-mode viewport canvas.
    pub fn draw_viewport(
        &mut self,
        ui: &mut egui::Ui,
        host: &EngineHost,
        cfg: &ElementSkillConfig,
        desired_subject: PreviewSubject,
        height: Option<f32>,
        is_popout: bool,
        actions: &mut ElementDebugActions,
    ) {
        self.draw_viewport_with_view(
            ui,
            ElementPreviewHostView::from_host(host),
            cfg,
            desired_subject,
            height,
            is_popout,
            actions,
        );
    }

    pub fn draw_viewport_with_view(
        &mut self,
        ui: &mut egui::Ui,
        view: ElementPreviewHostView<'_>,
        cfg: &ElementSkillConfig,
        desired_subject: PreviewSubject,
        height: Option<f32>,
        is_popout: bool,
        actions: &mut ElementDebugActions,
    ) {
        let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.05);
        self.sync_and_step_with_view(view, cfg, desired_subject, dt, actions);
        if !self.paused {
            ui.ctx().request_repaint();
        }

        // ── Preview Playback, View-Mode & Camera Control Strip ──
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 3.0);

            // Segmented Rendered / Abstract Logic switcher
            if ui
                .selectable_label(
                    self.view_mode == PreviewViewMode::Rendered,
                    t("elem_debug.preview.view_rendered") /* Rendered */,
                )
                .clicked()
            {
                self.view_mode = PreviewViewMode::Rendered;
            }
            if ui
                .selectable_label(
                    self.view_mode == PreviewViewMode::AbstractLogic,
                    t("elem_debug.preview.view_logic") /* Abstract Logic */,
                )
                .clicked()
            {
                self.view_mode = PreviewViewMode::AbstractLogic;
            }

            ui.separator();
            if ui
                .small_button(t("elem_debug.preview.replay") /* ↻ Replay */)
                .clicked()
            {
                self.replay_with_view(view, cfg, actions);
            }
            if ui
                .small_button(if self.paused {
                    t("elem_debug.preview.resume") /* ▶ Play */
                } else {
                    t("elem_debug.preview.pause") /* ⏸ Pause */
                })
                .clicked()
            {
                self.paused = !self.paused;
            }
            ui.checkbox(
                &mut self.auto_loop,
                t("elem_debug.preview.loop") /* Loop */,
            );

            for &(spd, lbl) in &[(0.25_f32, "0.25x"), (0.5_f32, "0.5x"), (1.0_f32, "1x")] {
                let active = (self.time_scale - spd).abs() < 0.05;
                if ui.selectable_label(active, lbl).clicked() {
                    self.time_scale = spd;
                }
            }

            ui.separator();
            ui.checkbox(
                &mut self.auto_orbit,
                t("elem_debug.preview.orbit") /* Orbit */,
            );
            if self.view_mode == PreviewViewMode::AbstractLogic {
                ui.checkbox(
                    &mut self.show_gas_hud,
                    t("elem_debug.preview.gas_hud") /* GAS HUD */,
                );
                ui.checkbox(
                    &mut self.show_radius_guides,
                    t("elem_debug.preview.rings") /* Rings */,
                );
            }
            ui.checkbox(
                &mut self.audition_audio,
                t("elem_debug.preview.audio") /* Audio */,
            );
            if ui
                .small_button(t("elem_debug.preview.reset_cam") /* Reset Cam */)
                .clicked()
            {
                self.reset_camera();
            }

            if !is_popout
                && ui
                    .small_button(t("elem_debug.preview.popout") /* 🗗 Pop-Out Window */)
                    .on_hover_text(
                        t("elem_debug.preview.popout_tip") /* Open a dedicated resizable floating Reaction Preview Window */,
                    )
                    .clicked()
            {
                self.popout_open = true;
            }
        });

        ui.add_space(3.0);

        // ── Interactive Dual-Mode Preview Canvas ──
        let w = ui.available_width().clamp(160.0, 2400.0);
        let h = match height {
            Some(fixed) => fixed.max(150.0),
            None => ui.available_height().clamp(160.0, 2000.0),
        };
        let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click_and_drag());

        // Interactive Orbit / Pan / Zoom camera controls (shared across BOTH views!)
        if resp.dragged_by(egui::PointerButton::Primary) {
            let d = resp.drag_delta();
            self.camera.yaw -= d.x * 0.010;
            self.camera.pitch = (self.camera.pitch + d.y * 0.008).clamp(0.08, 1.42);
        }
        if resp.dragged_by(egui::PointerButton::Secondary) {
            let d = resp.drag_delta();
            let (_, right, up) = self.camera.basis();
            let pan_scale = self.camera.distance * 0.0022;
            self.camera.target += (-right * d.x + up * d.y) * pan_scale;
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                self.camera.distance =
                    (self.camera.distance * (1.0 - scroll * 0.0018)).clamp(2.2, 16.0);
            }
        }
        if resp.double_clicked() {
            self.replay_with_view(view, cfg, actions);
        } else if resp.clicked() {
            // Single non-drag click anywhere on canvas toggles Rendered <-> Abstract Logic!
            self.view_mode = self.view_mode.toggle();
        }

        let hovered = resp.hovered();
        match self.view_mode {
            PreviewViewMode::Rendered => {
                self.paint_rendered_3dgs(ui, rect, hovered);
            }
            PreviewViewMode::AbstractLogic => {
                self.paint_abstract_logic(ui, rect, hovered);
            }
        }
    }

    fn effective_camera(&self) -> OrbitCamera {
        let mut eff_cam = self.camera.clone();
        if let Some((amp, rem, dur, freq)) = self.camera_shake {
            let fade = (rem / dur.max(1e-3)).clamp(0.0, 1.0);
            let t_s = self.total_sim_time * freq;
            let shake = Vec3::new(
                (t_s * 1.13).sin() * amp * fade,
                (t_s * 1.47 + 1.2).cos() * amp * fade * 0.8,
                (t_s * 0.91 + 2.4).sin() * amp * fade,
            );
            eff_cam.target += shake;
        }
        eff_cam
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Mode 1 (Default): Rendered 3DGS Splat + Volumetric VFX + HDR Bloom
    // ═══════════════════════════════════════════════════════════════════════
    fn paint_rendered_3dgs(&mut self, ui: &egui::Ui, rect: Rect, hovered: bool) {
        self.ensure_baked_splats_fresh();

        let rw = (rect.width() * 0.68).round().clamp(180.0, 360.0) as usize;
        let rh = (rect.height() * 0.68).round().clamp(112.0, 240.0) as usize;
        let n_px = rw * rh;

        if self.hdr_buf.len() != n_px {
            self.hdr_buf.resize(n_px, [0.0; 3]);
            self.bloom_buf.resize(n_px, [0.0; 3]);
            self.z_buf.resize(n_px, f32::INFINITY);
        }

        let eff_cam = self.effective_camera();
        let eye = eff_cam.eye_position();
        let view = Mat4::look_at_rh(eye, eff_cam.target, Vec3::Y);
        let aspect = rw as f32 / rh.max(1) as f32;
        let fov_rad = eff_cam.fov_y_deg.to_radians();
        let proj_m = Mat4::perspective_rh(fov_rad, aspect, 0.15, 60.0);
        let vp = proj_m * view;
        let inv_vp = vp.inverse();
        let focal_px = (rh as f32) / (2.0 * (fov_rad * 0.5).tan().max(0.05));

        // Dynamic reaction light color & intensity (pulses with active reaction!)
        let (light_pos, light_rgb, light_strength) = self.compute_reaction_point_light();

        // Collect ground contact shadow casters
        let mut casters: Vec<(Vec3, f32)> = Vec::with_capacity(8);
        for &id in self.world.entity_ids() {
            let active = self
                .world
                .get_comp::<EffectiveActive>(id)
                .map(|a| a.0)
                .unwrap_or(true);
            if !active {
                continue;
            }
            let p = entity_world_pos(&self.world, id);
            casters.push((p, 0.52));
        }

        // 1. Atmospheric dark studio backdrop + real perspective lit floor plane (`y = 0`) with contact AO & dynamic reaction light!
        for y in 0..rh {
            let v_norm = (y as f32 + 0.5) / rh as f32;
            let ndc_y = 1.0 - v_norm * 2.0;
            let sky_r = 0.016 + 0.020 * v_norm;
            let sky_g = 0.022 + 0.026 * v_norm;
            let sky_b = 0.036 + 0.042 * v_norm;

            for x in 0..rw {
                let idx = y * rw + x;
                self.z_buf[idx] = f32::INFINITY;

                let u_norm = (x as f32 + 0.5) / rw as f32;
                let ndc_x = u_norm * 2.0 - 1.0;

                // Intersect camera ray with studio floor y = 0
                let p_far = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
                let mut col = [sky_r, sky_g, sky_b];
                if p_far.w.abs() > 1e-5 {
                    let far_w = p_far.truncate() / p_far.w;
                    let rd = (far_w - eye).normalize_or_zero();
                    if rd.y < -0.002 && eye.y > 0.0 {
                        let t_hit = -eye.y / rd.y;
                        if t_hit > 0.05 && t_hit < 26.0 {
                            let hit = eye + rd * t_hit;
                            let r2 = hit.x * hit.x + hit.z * hit.z;
                            if r2 < 36.0 {
                                let fade = (1.0 - (r2 / 36.0)).clamp(0.0, 1.0).powf(1.6);
                                // Subtle studio slate surface tone (no debug wireframe grid!)
                                let checker = (((hit.x * 2.0).floor() as i32
                                    + (hit.z * 2.0).floor() as i32)
                                    & 1) as f32;
                                let base = 0.042 + checker * 0.007;
                                let mut fr = base * 0.90;
                                let mut fg = base * 0.98;
                                let mut fb = base * 1.15;

                                // Contact AO under scene props
                                let mut ao = 1.0_f32;
                                for &(cp, cr) in &casters {
                                    let dx = hit.x - cp.x;
                                    let dz = hit.z - cp.z;
                                    let d2 = dx * dx + dz * dz;
                                    let att = (-d2 / (cr * cr * 1.15)).exp();
                                    ao *= 1.0 - att * 0.62;
                                }
                                fr *= ao;
                                fg *= ao;
                                fb *= ao;

                                // Dynamic reaction point light illuminating the studio floor!
                                let dl = light_pos - hit;
                                let dist2 = dl.length_squared().max(0.18);
                                let atten = (light_strength / (1.0 + dist2 * 0.55)).min(2.2);
                                fr += light_rgb[0] * atten * 0.24;
                                fg += light_rgb[1] * atten * 0.24;
                                fb += light_rgb[2] * atten * 0.24;

                                // Subtle luminous expanding wave sheen on floor during blast/splash
                                for ring in &self.rings {
                                    let tn = (ring.age / ring.ttl.max(0.05)).clamp(0.0, 1.0);
                                    let cr = 0.18 + ring.max_radius * tn.sqrt();
                                    let d = Vec2::new(hit.x - ring.center.x, hit.z - ring.center.z)
                                        .length();
                                    let band = (-((d - cr).abs() * 5.2).powi(2)).exp()
                                        * (1.0 - tn)
                                        * if ring.filled { 0.48 } else { 0.30 };
                                    if band > 0.004 {
                                        fr += (ring.color[0] as f32 / 255.0) * band;
                                        fg += (ring.color[1] as f32 / 255.0) * band;
                                        fb += (ring.color[2] as f32 / 255.0) * band;
                                    }
                                }

                                col[0] = sky_r * (1.0 - fade) + fr * fade;
                                col[1] = sky_g * (1.0 - fade) + fg * fade;
                                col[2] = sky_b * (1.0 - fade) + fb * fade;

                                // Store floor depth so splats below floor don't bleed through
                                let clip_hit = vp * Vec4::new(hit.x, hit.y, hit.z, 1.0);
                                if clip_hit.w > 1e-4 {
                                    self.z_buf[idx] = clip_hit.z / clip_hit.w;
                                }
                            }
                        }
                    }
                }
                self.hdr_buf[idx] = col;
            }
        }

        // 2. Rasterize Z-buffered baked 3DGS entity splats with 3-point + dynamic reaction lighting
        let key_dir = Vec3::new(0.54, 0.78, 0.42).normalize();
        let fill_dir = Vec3::new(-0.62, 0.28, -0.46).normalize();

        for pt in &self.baked_splats {
            let clip = vp * Vec4::new(pt.pos.x, pt.pos.y, pt.pos.z, 1.0);
            if clip.w <= 0.15 {
                continue;
            }
            let ndc = clip.truncate() / clip.w;
            if ndc.x < -1.15 || ndc.x > 1.15 || ndc.y < -1.15 || ndc.y > 1.15 || ndc.z < 0.0 || ndc.z > 1.0 {
                continue;
            }
            let sx = (ndc.x * 0.5 + 0.5) * rw as f32;
            let sy = (0.5 - ndc.y * 0.5) * rh as f32;
            let px_rad = (pt.radius * focal_px / clip.w).clamp(1.2, 11.0);
            let ri = px_rad.ceil() as i32;

            let view_dir = (eye - pt.pos).normalize_or_zero();
            let key = pt.normal.dot(key_dir).max(0.0);
            let fill = pt.normal.dot(fill_dir).max(0.0) * 0.30;
            let rim = (1.0 - pt.normal.dot(view_dir).abs()).powf(2.6) * 0.26;
            let half_v = (key_dir + view_dir).normalize_or_zero();
            let spec = pt.normal.dot(half_v).max(0.0).powf(22.0) * 0.28;

            let to_light = light_pos - pt.pos;
            let ld2 = to_light.length_squared().max(0.20);
            let l_ndotl = pt.normal.dot(to_light.normalize_or_zero()).max(0.18);
            let l_att = (light_strength * l_ndotl / (1.0 + ld2 * 0.55)).min(2.2);

            let base_lit = 0.24 + key * 0.82 + fill + rim;
            let em = pt.emissive;
            let cr = pt.rgb[0] * (base_lit + em * 0.88) + light_rgb[0] * l_att * 0.32 + spec;
            let cg = pt.rgb[1] * (base_lit + em * 0.88) + light_rgb[1] * l_att * 0.32 + spec;
            let cb = pt.rgb[2] * (base_lit + em * 0.88) + light_rgb[2] * l_att * 0.32 + spec;

            let cx = sx as i32;
            let cy = sy as i32;
            let min_y = (cy - ri).max(0);
            let max_y = (cy + ri).min(rh as i32 - 1);
            let min_x = (cx - ri).max(0);
            let max_x = (cx + ri).min(rw as i32 - 1);
            let inv_r2 = 1.0 / (px_rad * px_rad).max(0.5);

            for py in min_y..=max_y {
                let dy = py as f32 + 0.5 - sy;
                let row = py as usize * rw;
                for px in min_x..=max_x {
                    let dx = px as f32 + 0.5 - sx;
                    let d2 = (dx * dx + dy * dy) * inv_r2;
                    if d2 > 1.0 {
                        continue;
                    }
                    let idx = row + px as usize;
                    if ndc.z < self.z_buf[idx] {
                        let edge = (1.0 - d2 * 0.28).clamp(0.65, 1.0);
                        self.z_buf[idx] = ndc.z;
                        self.hdr_buf[idx] = [cr * edge, cg * edge, cb * edge];
                    }
                }
            }
        }

        // 3. Depth-tested volumetric VFX Gaussian splats (`VfxSimulator::build_overlay_splats`)!
        let overlay = self
            .vfx
            .build_overlay_splats(None, 0, 0, &[], self.total_sim_time);
        struct VfxSplatDraw {
            depth: f32,
            ndc_z: f32,
            sx: f32,
            sy: f32,
            px_rad: f32,
            rgb: [f32; 3],
            alpha: f32,
            additive: bool,
        }
        let max_vfx = 1200usize;
        let stride = (overlay.splats.len() / max_vfx).max(1);
        let mut vfx_draws: Vec<VfxSplatDraw> = Vec::with_capacity(overlay.splats.len().min(max_vfx));
        for (idx, s) in overlay.splats.iter().enumerate() {
            if idx % stride != 0 {
                continue;
            }
            let pos = s.position();
            if !pos.is_finite() {
                continue;
            }
            let clip = vp * Vec4::new(pos.x, pos.y, pos.z, 1.0);
            if clip.w <= 0.15 {
                continue;
            }
            let ndc = clip.truncate() / clip.w;
            if ndc.x < -1.25 || ndc.x > 1.25 || ndc.y < -1.25 || ndc.y > 1.25 || ndc.z < 0.0 || ndc.z > 1.0 {
                continue;
            }
            let (rgb_u8, _) = unpack_rgb_ramp(s.cov0_color[3]);
            let cov = s.cov3d();
            let trace = (cov[0] + cov[3] + cov[5]).max(1e-6);
            let world_r = (trace / 3.0).sqrt().clamp(0.03, 0.58);
            let px_rad = (world_r * focal_px / clip.w).clamp(1.8, 34.0);
            let alpha = s.pos_density[3].clamp(0.08, 0.95);
            let lin = [
                (rgb_u8[0] as f32 / 255.0).powf(1.9),
                (rgb_u8[1] as f32 / 255.0).powf(1.9),
                (rgb_u8[2] as f32 / 255.0).powf(1.9),
            ];
            let lum = lin[0] * 0.3 + lin[1] * 0.6 + lin[2] * 0.1;
            let sat = (lin[0].max(lin[1]).max(lin[2]) - lin[0].min(lin[1]).min(lin[2])).max(0.0);
            // Bright saturated flames / sparks / lightning blend additively for lush HDR glow!
            let additive = lum > 0.32 && sat > 0.18;
            let boost = if additive { 1.45 } else { 1.05 };
            vfx_draws.push(VfxSplatDraw {
                depth: clip.w,
                ndc_z: ndc.z,
                sx: (ndc.x * 0.5 + 0.5) * rw as f32,
                sy: (0.5 - ndc.y * 0.5) * rh as f32,
                px_rad,
                rgb: [lin[0] * boost, lin[1] * boost, lin[2] * boost],
                alpha,
                additive,
            });
        }
        vfx_draws.sort_by(|a, b| {
            b.depth
                .partial_cmp(&a.depth)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        for vd in &vfx_draws {
            let ri = (vd.px_rad * 1.35).ceil() as i32;
            let cx = vd.sx as i32;
            let cy = vd.sy as i32;
            let min_y = (cy - ri).max(0);
            let max_y = (cy + ri).min(rh as i32 - 1);
            let min_x = (cx - ri).max(0);
            let max_x = (cx + ri).min(rw as i32 - 1);
            let inv_r2 = 1.0 / (vd.px_rad * vd.px_rad).max(1.0);

            for py in min_y..=max_y {
                let dy = py as f32 + 0.5 - vd.sy;
                let row = py as usize * rw;
                for px in min_x..=max_x {
                    let dx = px as f32 + 0.5 - vd.sx;
                    let r2 = (dx * dx + dy * dy) * inv_r2;
                    if r2 > 1.8 {
                        continue;
                    }
                    let idx = row + px as usize;
                    if vd.ndc_z > self.z_buf[idx] + 0.002 {
                        continue;
                    }
                    let gauss = (-2.4 * r2).exp();
                    let a = (vd.alpha * gauss).clamp(0.0, 0.96);
                    if a < 0.008 {
                        continue;
                    }
                    let dst = &mut self.hdr_buf[idx];
                    if vd.additive {
                        let add = a * 0.72;
                        dst[0] += vd.rgb[0] * add;
                        dst[1] += vd.rgb[1] * add;
                        dst[2] += vd.rgb[2] * add;
                    } else {
                        let inv_a = 1.0 - a;
                        dst[0] = dst[0] * inv_a + vd.rgb[0] * a;
                        dst[1] = dst[1] * inv_a + vd.rgb[1] * a;
                        dst[2] = dst[2] * inv_a + vd.rgb[2] * a;
                    }
                }
            }
        }

        // 4. Glowing 3D Jagged Lightning Bolts directly in HDR space
        for bolt in &self.vfx.lightning_bolts {
            let fade = (1.0 - bolt.age / bolt.ttl.max(0.05)).clamp(0.0, 1.0);
            for &(a, b, _) in &bolt.segments {
                let ca = vp * Vec4::new(a.x, a.y, a.z, 1.0);
                let cb = vp * Vec4::new(b.x, b.y, b.z, 1.0);
                if ca.w <= 0.15 || cb.w <= 0.15 {
                    continue;
                }
                let na = ca.truncate() / ca.w;
                let nb = cb.truncate() / cb.w;
                let x0 = (na.x * 0.5 + 0.5) * rw as f32;
                let y0 = (0.5 - na.y * 0.5) * rh as f32;
                let x1 = (nb.x * 0.5 + 0.5) * rw as f32;
                let y1 = (0.5 - nb.y * 0.5) * rh as f32;
                raster_hdr_glow_line(
                    &mut self.hdr_buf,
                    rw,
                    rh,
                    x0,
                    y0,
                    x1,
                    y1,
                    [0.95 * fade, 0.72 * fade, 1.95 * fade],
                    [2.4 * fade, 2.2 * fade, 2.6 * fade],
                );
            }
        }

        // 5. Fast 3×3 bright-pass HDR bloom + ACES-like filmic tone mapping -> sRGB ColorImage
        for y in 0..rh {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(rh - 1);
            for x in 0..rw {
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(rw - 1);
                let mut br = 0.0_f32;
                let mut bg = 0.0_f32;
                let mut bb = 0.0_f32;
                for ny in y0..=y1 {
                    let nrow = ny * rw;
                    for nx in x0..=x1 {
                        let c = self.hdr_buf[nrow + nx];
                        let m = c[0].max(c[1]).max(c[2]);
                        if m > 0.78 {
                            let excess = (m - 0.78) / m.max(1e-4);
                            br += c[0] * excess;
                            bg += c[1] * excess;
                            bb += c[2] * excess;
                        }
                    }
                }
                self.bloom_buf[y * rw + x] = [br * 0.055, bg * 0.055, bb * 0.055];
            }
        }

        let mut pixels = Vec::with_capacity(n_px);
        for i in 0..n_px {
            let c = self.hdr_buf[i];
            let b = self.bloom_buf[i];
            let r = filmic_srgb_u8(c[0] + b[0]);
            let g = filmic_srgb_u8(c[1] + b[1]);
            let bl = filmic_srgb_u8(c[2] + b[2]);
            pixels.push(Color32::from_rgb(r, g, bl));
        }

        let image = ColorImage {
            size: [rw, rh],
            pixels,
        };
        let tex_id = match &mut self.render_tex {
            Some(tex) => {
                tex.set(image, TextureOptions::LINEAR);
                tex.id()
            }
            None => {
                let tex = ui
                    .ctx()
                    .load_texture("splax_elem_preview_rendered", image, TextureOptions::LINEAR);
                let id = tex.id();
                self.render_tex = Some(tex);
                id
            }
        };

        let painter = ui.painter_at(rect);
        painter.image(
            tex_id,
            rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );

        // Minimal clean top-right click-to-toggle mode pill (zero viewport clutter!)
        draw_mode_pill(
            &painter,
            rect,
            t("elem_debug.preview.pill_rendered") /* Rendered FX · Click for Logic */,
            Color32::from_rgb(112, 206, 255),
            hovered,
        );

        // Show subtle interaction hint only while hovered
        if hovered {
            let hint_text = t("elem_debug.preview.click_toggle_hint") /* Click: Toggle View · Drag: Orbit · Scroll: Zoom · DblClick: Replay */;
            let hg = painter.layout_no_wrap(
                hint_text.to_string(),
                FontId::proportional(9.5),
                Color32::from_rgba_unmultiplied(210, 224, 242, 215),
            );
            let hrect = Rect::from_min_size(
                pos2(
                    rect.right() - hg.size().x - 16.0,
                    rect.bottom() - hg.size().y - 10.0,
                ),
                hg.size() + vec2(10.0, 4.0),
            );
            painter.rect_filled(
                hrect,
                CornerRadius::same(3),
                Color32::from_rgba_unmultiplied(10, 14, 22, 165),
            );
            painter.galley(
                hrect.min + vec2(5.0, 2.0),
                hg,
                Color32::from_rgba_unmultiplied(210, 224, 242, 215),
            );
        }

        // Crisp border
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, theme::BORDER_STRONG),
            egui::StrokeKind::Inside,
        );
    }

    fn compute_reaction_point_light(&self) -> (Vec3, [f32; 3], f32) {
        let pulse = (1.0 - (self.elapsed_cycle / 1.4).clamp(0.0, 1.0)).powf(1.2);
        let shimmer = 0.85 + 0.15 * (self.total_sim_time * 11.0).sin();
        match self.subject {
            PreviewSubject::Reaction(kind) => {
                let [r, g, b] = kind.color_rgb();
                let rgb = [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0];
                let base_str = match kind {
                    ReactionKind::Explode => 3.2 * pulse + 0.55,
                    ReactionKind::BurnLevel2 => 1.75 * shimmer,
                    ReactionKind::BurnLevel1 => 1.15 * shimmer,
                    ReactionKind::Conduct => 2.5 * pulse + 0.65 * shimmer,
                    ReactionKind::Diffuse => 1.65 * shimmer,
                    ReactionKind::Flourish => 1.35 * shimmer,
                    ReactionKind::Freeze | ReactionKind::Frost => 1.15,
                    _ => 0.75 + 0.8 * pulse,
                };
                (Vec3::new(0.0, 0.95, 0.0), rgb, base_str)
            }
            PreviewSubject::Projectile(elem) => {
                let rgb = elem.color_f32();
                (Vec3::new(0.0, 1.0, 0.0), rgb, 1.3 * shimmer)
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Mode 2 (Click-to-Toggle): Redesigned Minimalist Abstract Logic Blueprint
    // ═══════════════════════════════════════════════════════════════════════
    fn paint_abstract_logic(&self, ui: &egui::Ui, rect: Rect, hovered: bool) {
        let painter = ui.painter_at(rect);
        let is_zh = current_language() == UiLanguage::ZhCn;

        // 1. Clean technical dark blueprint backdrop
        painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(10, 15, 23));

        let eff_cam = self.effective_camera();
        let vw = rect.width().round().max(1.0) as u32;
        let vh = rect.height().round().max(1.0) as u32;
        let proj = Projector::new(&eff_cam, rect, vw, vh);

        // 2. Minimalist Polar Blueprint Reticle on y = 0 (clean concentric range rings + axes)
        for &r_m in &[1.0_f32, 2.0, 3.2] {
            let alpha = if r_m > 2.5 { 34 } else { 48 };
            draw_ground_circle_dashed(
                &painter,
                &proj,
                Vec3::ZERO,
                r_m,
                Color32::from_rgba_unmultiplied(92, 134, 186, alpha),
                1.0,
                28,
            );
        }
        // Subtle X / Z blueprint axes
        let axis_col = Color32::from_rgba_unmultiplied(84, 118, 160, 56);
        if let (Some(a), Some(b)) = (
            proj.project(Vec3::new(-3.4, 0.0, 0.0)),
            proj.project(Vec3::new(3.4, 0.0, 0.0)),
        ) {
            painter.line_segment([a, b], Stroke::new(1.0, axis_col));
        }
        if let (Some(a), Some(b)) = (
            proj.project(Vec3::new(0.0, 0.0, -3.4)),
            proj.project(Vec3::new(0.0, 0.0, 3.4)),
        ) {
            painter.line_segment([a, b], Stroke::new(1.0, axis_col));
        }

        // 3. Radius Guides (Blast / GAS AoE / Wind) with clean meter labels
        if self.show_radius_guides {
            if self.stage_blast_radius > 0.1 {
                draw_ground_circle(
                    &painter,
                    &proj,
                    Vec3::new(0.0, 0.02, 0.0),
                    self.stage_blast_radius,
                    Color32::from_rgba_unmultiplied(255, 112, 82, 165),
                    1.5,
                );
                if let Some(lp) =
                    proj.project(Vec3::new(self.stage_blast_radius, 0.05, 0.0))
                {
                    painter.text(
                        lp + vec2(4.0, -6.0),
                        Align2::LEFT_CENTER,
                        format!("R {:.1}m", self.stage_blast_radius),
                        FontId::monospace(9.5),
                        Color32::from_rgb(255, 138, 110),
                    );
                }
            }
            if self.stage_aoe_radius > 0.1
                && (self.stage_aoe_radius - self.stage_blast_radius).abs() > 0.15
            {
                draw_ground_circle_dashed(
                    &painter,
                    &proj,
                    Vec3::new(0.0, 0.03, 0.0),
                    self.stage_aoe_radius,
                    Color32::from_rgba_unmultiplied(104, 236, 156, 155),
                    1.4,
                    32,
                );
            }
            if self.stage_wind_radius > 0.1 {
                draw_ground_circle_dashed(
                    &painter,
                    &proj,
                    Vec3::new(0.0, 0.04, 0.0),
                    self.stage_wind_radius,
                    Color32::from_rgba_unmultiplied(118, 244, 208, 125),
                    1.2,
                    32,
                );
            }
        }

        // Animated expanding shockwave / ripple waves
        for ring in &self.rings {
            let tn = (ring.age / ring.ttl.max(0.05)).clamp(0.0, 1.0);
            let cur_r = (0.2 + ring.max_radius * tn.sqrt()).max(0.1);
            let alpha = ((1.0 - tn) * 210.0) as u8;
            let [r, g, b] = ring.color;
            draw_ground_circle(
                &painter,
                &proj,
                Vec3::new(ring.center.x, 0.05, ring.center.z),
                cur_r,
                Color32::from_rgba_unmultiplied(r, g, b, alpha),
                if ring.filled { 2.4_f32 } else { 1.6_f32 },
            );
        }

        // 4. Reaction-Specific Abstract Causal Flow Schematics (Arrows, Chains, Fields!)
        self.paint_reaction_causal_vectors(&painter, &proj, is_zh);

        // 5. Abstract Geometric Element Nodes (Clean glowing ring + crisp element symbol, ZERO messy blobs)
        let mut node_idx = 0usize;
        for &id in self.world.entity_ids() {
            let active = self
                .world
                .get_comp::<EffectiveActive>(id)
                .map(|a| a.0)
                .unwrap_or_else(|| {
                    self.world.get_comp::<Active>(id).map(|a| a.0).unwrap_or(true)
                });
            if !active {
                continue;
            }
            let name = self
                .world
                .get_comp::<Name>(id)
                .map(|n| n.0.clone())
                .unwrap_or_default();
            let pos = entity_world_pos(&self.world, id);
            let Some(sp) = proj.project(pos) else {
                continue;
            };
            if !rect.contains(sp) {
                continue;
            }

            // Transient projectiles / dip orbs render as clean animated vector dots
            if name.starts_with("__") {
                let col = self
                    .world
                    .get_comp::<PixelMaterialComp>(id)
                    .map(|m| Color32::from_rgb(m.color[0], m.color[1], m.color[2]))
                    .unwrap_or(Color32::from_rgb(200, 230, 255));
                painter.circle_filled(sp, 5.5, col.gamma_multiply(0.32));
                painter.circle_filled(sp, 2.8, col);
                continue;
            }

            node_idx += 1;
            let elem = self.world.get_comp::<ElementalComp>(id);
            let primary = elem
                .as_ref()
                .map(|e| e.primary)
                .unwrap_or(ElementType::Default);
            let secondary = elem.as_ref().and_then(|e| e.secondary);
            let burn_lv = elem.as_ref().map(|e| e.effective_burn_level()).unwrap_or(0);
            let col = if primary != ElementType::Default {
                elem_color32(primary)
            } else {
                Color32::from_rgb(142, 168, 204)
            };

            // Ground drop pin line showing spatial anchor cleanly
            if let Some(gp) = proj.project(Vec3::new(pos.x, 0.0, pos.z)) {
                painter.line_segment(
                    [gp, sp],
                    Stroke::new(1.0, col.gamma_multiply(0.35)),
                );
                painter.circle_filled(gp, 2.6, col.gamma_multiply(0.55));
            }

            let node_r = 16.0_f32;
            // Subtle outer glow ring
            painter.circle_filled(
                sp,
                node_r + 5.0,
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 26),
            );
            // Node body
            painter.circle_filled(sp, node_r, Color32::from_rgb(16, 22, 33));
            painter.circle_stroke(sp, node_r, Stroke::new(2.0, col));

            // Secondary element coating outer ring (e.g. Frost / Conduct / Burn)
            if let Some(sec) = secondary {
                let scol = elem_color32(sec);
                painter.circle_stroke(sp, node_r + 4.5, Stroke::new(1.6, scol));
            } else if burn_lv >= 2 {
                painter.circle_stroke(
                    sp,
                    node_r + 4.5,
                    Stroke::new(2.0, Color32::from_rgb(255, 198, 72)),
                );
            }

            // Crisp central element glyph (`火 / 水 / 冰 / 雷 / 风 / 草 / 土` or EN short)
            let glyph = if primary != ElementType::Default {
                elem_short_label(primary)
            } else if is_zh {
                "体"
            } else {
                "E"
            };
            painter.text(
                sp,
                Align2::CENTER_CENTER,
                glyph,
                FontId::proportional(12.5),
                col,
            );

            // Clean Conduct hop badge (`① ② ③`)
            if matches!(self.subject, PreviewSubject::Reaction(ReactionKind::Conduct)) {
                let hop_p = sp + vec2(node_r * 0.78, -node_r * 0.78);
                painter.circle_filled(hop_p, 7.0, Color32::from_rgb(196, 128, 255));
                painter.text(
                    hop_p,
                    Align2::CENTER_CENTER,
                    format!("{node_idx}"),
                    FontId::monospace(9.5),
                    Color32::from_rgb(12, 16, 22),
                );
            }

            // Compact non-overlapping GAS bar directly beneath node (only when show_gas_hud)
            if self.show_gas_hud {
                if let Some(asc) = self.world.get_comp::<AbilitySystemComp>(id) {
                    let snap = asc.inspect_snapshot();
                    let mut bar_y = sp.y + node_r + 8.0;
                    if let Some(&(_, hp)) = snap.attributes.get("Health") {
                        let max_hp = snap
                            .attributes
                            .get("MaxHealth")
                            .map(|&(_, m)| m)
                            .unwrap_or(100.0)
                            .max(1.0);
                        let frac = (hp / max_hp).clamp(0.0, 1.0);
                        let bar_w = 42.0_f32;
                        let bar_rect =
                            Rect::from_center_size(pos2(sp.x, bar_y), vec2(bar_w, 4.5));
                        painter.rect_filled(
                            bar_rect,
                            CornerRadius::same(2),
                            Color32::from_rgb(24, 30, 42),
                        );
                        let hp_col = if frac > 0.5 {
                            Color32::from_rgb(80, 224, 128)
                        } else if frac > 0.25 {
                            Color32::from_rgb(240, 186, 66)
                        } else {
                            Color32::from_rgb(242, 82, 82)
                        };
                        painter.rect_filled(
                            Rect::from_min_max(
                                bar_rect.min,
                                pos2(bar_rect.left() + bar_w * frac, bar_rect.bottom()),
                            ),
                            CornerRadius::same(2),
                            hp_col,
                        );
                        bar_y += 9.0;
                    }
                    if let Some(&(base_spd, cur_spd)) = snap.attributes.get("MoveSpeed") {
                        if (cur_spd - base_spd).abs() > 0.05 && base_spd > 1e-4 {
                            let ratio = cur_spd / base_spd;
                            let spd_txt = if is_zh {
                                format!("移速 ×{ratio:.2}")
                            } else {
                                format!("Spd ×{ratio:.2}")
                            };
                            painter.text(
                                pos2(sp.x, bar_y),
                                Align2::CENTER_CENTER,
                                spd_txt,
                                FontId::monospace(9.0),
                                Color32::from_rgb(138, 228, 255),
                            );
                        }
                    }
                }
            }
        }

        // 6. Real jagged electric arcs (rendered crisp in schematic mode too!)
        for bolt in &self.vfx.lightning_bolts {
            let fade = (1.0 - bolt.age / bolt.ttl.max(0.05)).clamp(0.0, 1.0);
            let outer = Color32::from_rgba_unmultiplied(196, 128, 255, (fade * 145.0) as u8);
            let core = Color32::from_rgba_unmultiplied(244, 232, 255, (fade * 245.0) as u8);
            for &(a, b, _) in &bolt.segments {
                if let (Some(pa), Some(pb)) = (proj.project(a), proj.project(b)) {
                    painter.line_segment([pa, pb], Stroke::new(3.6, outer));
                    painter.line_segment([pa, pb], Stroke::new(1.5, core));
                }
            }
        }

        // 7. Floating crisp GAS delta numbers (`-35`, `+5`)
        for pop in &self.popups {
            if let Some(sp) = proj.project(pop.pos) {
                let fade = (1.0 - pop.age / pop.ttl.max(0.05)).clamp(0.0, 1.0);
                let c = Color32::from_rgba_unmultiplied(
                    pop.color.r(),
                    pop.color.g(),
                    pop.color.b(),
                    (fade * 255.0) as u8,
                );
                painter.text(sp, Align2::CENTER_CENTER, &pop.text, FontId::proportional(13.5), c);
            }
        }

        // 8. Top-Left Symbolic Equation Ribbon (`[火] + [雷] ━━▶ [爆炸]`)
        self.paint_top_formula_ribbon(&painter, rect, is_zh);

        // 9. Top-Right Click-to-Toggle Mode Pill
        draw_mode_pill(
            &painter,
            rect,
            t("elem_debug.preview.pill_logic") /* Abstract Logic · Click for Rendered */,
            Color32::from_rgb(132, 240, 186),
            hovered,
        );

        // 10. Bottom Clean Logic Summary Strip (Non-overlapping GAS / PHY / SFX / CAM pills)
        self.paint_bottom_logic_strip(&painter, rect, is_zh);

        // Subtle stats & hover hint (also keeps canonical i18n keys live)
        let stats_txt = tf(
            "elem_debug.preview.hud_stats",
            &[
                ("t", &format!("{:.1}", self.elapsed_cycle)),
                ("p", &self.vfx.particle_count()),
                ("a", &self.vfx.lightning_bolt_count()),
            ],
        ) /* t={t}s · {p} VFX · {a} Arcs */;
        painter.text(
            pos2(rect.right() - 8.0, rect.top() + 28.0),
            Align2::RIGHT_TOP,
            stats_txt,
            FontId::monospace(9.0),
            Color32::from_rgba_unmultiplied(142, 162, 190, 175),
        );
        if hovered {
            let _ = t("elem_debug.preview.cam_hint") /* LMB Orbit · Scroll Zoom · DblClick Replay */;
            let _ = match self.subject {
                PreviewSubject::Reaction(r) => tf(
                    "elem_debug.preview.hud_reaction",
                    &[("name", &reaction_short_label(r))],
                ) /* Reaction Preview: {name} */,
                PreviewSubject::Projectile(e) => tf(
                    "elem_debug.preview.hud_projectile",
                    &[("name", &elem_short_label(e))],
                ) /* Projectile Preview: {name} */,
            };
        }

        // Crisp border
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, theme::BORDER_STRONG),
            egui::StrokeKind::Inside,
        );
    }

    fn paint_reaction_causal_vectors(
        &self,
        painter: &egui::Painter,
        proj: &Projector,
        is_zh: bool,
    ) {
        let phase = (self.total_sim_time * 1.6) % 1.0;
        match self.subject {
            PreviewSubject::Reaction(ReactionKind::Explode) => {
                // 8 radial impulse vectors pushing outward from origin
                let col = Color32::from_rgba_unmultiplied(255, 118, 76, 190);
                let len = 0.75 + 1.45 * phase;
                for i in 0..8 {
                    let ang = (i as f32 / 8.0) * std::f32::consts::TAU;
                    let dir = Vec3::new(ang.cos(), 0.0, ang.sin());
                    draw_3d_arrow(painter, proj, dir * 0.45 + Vec3::Y * 0.42, dir * len + Vec3::Y * 0.42, col, 1.6);
                }
            }
            PreviewSubject::Reaction(ReactionKind::Conduct) => {
                // Animated BFS hop arrows across the 3 conductor nodes
                let pts = [
                    Vec3::new(-1.7, 0.35, 0.15),
                    Vec3::new(0.0, 0.35, -0.25),
                    Vec3::new(1.7, 0.35, 0.25),
                ];
                let col = Color32::from_rgb(208, 144, 255);
                for seg in 0..2 {
                    draw_3d_arrow(painter, proj, pts[seg], pts[seg + 1], col, 2.0);
                    let pulse_p = pts[seg].lerp(pts[seg + 1], phase);
                    if let Some(sp) = proj.project(pulse_p) {
                        painter.circle_filled(sp, 4.2, Color32::from_rgb(246, 224, 255));
                    }
                }
            }
            PreviewSubject::Reaction(ReactionKind::Diffuse) => {
                // Parallel wind streamlines + dashed ember leap arc across gap
                let wcol = Color32::from_rgba_unmultiplied(116, 242, 206, 170);
                for lane in -1_i32..=1 {
                    let z = (lane as f32) * 0.78;
                    let x = phase * 3.6 - 1.8;
                    draw_3d_arrow(
                        painter,
                        proj,
                        Vec3::new(x, 0.55, z),
                        Vec3::new(x + 1.0, 0.55, z),
                        wcol,
                        1.5,
                    );
                }
                // Parabolic ember leap arc from Brazier (-1.6) -> DownwindGrass (+1.75)
                let acol = Color32::from_rgba_unmultiplied(255, 168, 72, 215);
                let mut prev: Option<Pos2> = None;
                for s in 0..=16 {
                    let u = s as f32 / 16.0;
                    let x = -1.6 + 3.35 * u;
                    let y = 0.45 + (std::f32::consts::PI * u).sin() * 1.15;
                    let cur = proj.project(Vec3::new(x, y, 0.0));
                    if s % 2 == 1 {
                        if let (Some(a), Some(b)) = (prev, cur) {
                            painter.line_segment([a, b], Stroke::new(1.8, acol));
                        }
                    }
                    prev = cur;
                }
                let dot_x = -1.6 + 3.35 * phase;
                let dot_y = 0.45 + (std::f32::consts::PI * phase).sin() * 1.15;
                if let Some(sp) = proj.project(Vec3::new(dot_x, dot_y, 0.0)) {
                    painter.circle_filled(sp, 4.5, Color32::from_rgb(255, 208, 96));
                }
            }
            PreviewSubject::Reaction(ReactionKind::BurnLevel1 | ReactionKind::BurnLevel2) => {
                let is_lv2 = matches!(self.subject, PreviewSubject::Reaction(ReactionKind::BurnLevel2));
                let col = if is_lv2 {
                    Color32::from_rgb(255, 188, 66)
                } else {
                    Color32::from_rgb(255, 118, 48)
                };
                draw_3d_arrow(
                    painter,
                    proj,
                    Vec3::new(-0.45, 0.52, 0.0),
                    Vec3::new(0.75, 0.52, 0.12),
                    col,
                    2.0,
                );
                let r = 0.55 + phase * if is_lv2 { 1.35 } else { 0.95 };
                draw_ground_circle_dashed(painter, proj, Vec3::new(-0.45, 0.06, 0.0), r, col, 1.4, 24);
            }
            PreviewSubject::Reaction(ReactionKind::Evaporate) => {
                // Upward convection arrows + soft cloud reticle
                let col = Color32::from_rgba_unmultiplied(198, 224, 248, 195);
                for &(ox, oz) in &[(-0.45, -0.2), (0.0, 0.15), (0.45, -0.15)] {
                    let y0 = 0.25 + phase * 0.65;
                    draw_3d_arrow(
                        painter,
                        proj,
                        Vec3::new(ox, y0, oz),
                        Vec3::new(ox, y0 + 0.85, oz),
                        col,
                        1.6,
                    );
                }
                draw_ground_circle_dashed(
                    painter,
                    proj,
                    Vec3::new(0.0, 1.35, 0.0),
                    0.85,
                    Color32::from_rgba_unmultiplied(212, 232, 255, 130),
                    1.3,
                    20,
                );
            }
            PreviewSubject::Reaction(ReactionKind::Extinguish) => {
                // Converging blue arrows cancelling fire core
                let col = Color32::from_rgb(76, 196, 255);
                for i in 0..4 {
                    let ang = (i as f32 / 4.0) * std::f32::consts::TAU + 0.4;
                    let outer = Vec3::new(ang.cos() * 1.4, 0.45, ang.sin() * 1.4);
                    let inner = Vec3::new(ang.cos() * 0.42, 0.45, ang.sin() * 0.42);
                    draw_3d_arrow(painter, proj, outer, inner, col, 1.7);
                }
                if let Some(c) = proj.project(Vec3::new(0.0, 0.95, 0.0)) {
                    painter.text(
                        c,
                        Align2::CENTER_CENTER,
                        if is_zh { "✕ 熄灭" } else { "✕ Clear" },
                        FontId::proportional(11.0),
                        Color32::from_rgb(138, 222, 255),
                    );
                }
            }
            PreviewSubject::Reaction(ReactionKind::Frost | ReactionKind::Freeze) => {
                // Hexagonal crystalline lock lattice around target
                let is_freeze = matches!(self.subject, PreviewSubject::Reaction(ReactionKind::Freeze));
                let col = Color32::from_rgb(152, 238, 255);
                let rad = if is_freeze { 0.95 } else { 0.82 };
                let mut prev: Option<Pos2> = None;
                for i in 0..=6 {
                    let ang = (i as f32 / 6.0) * std::f32::consts::TAU + self.total_sim_time * 0.3;
                    let pt = Vec3::new(ang.cos() * rad, 0.48, ang.sin() * rad);
                    let cur = proj.project(pt);
                    if let (Some(a), Some(b)) = (prev, cur) {
                        painter.line_segment([a, b], Stroke::new(if is_freeze { 2.0 } else { 1.4 }, col));
                    }
                    prev = cur;
                }
            }
            PreviewSubject::Reaction(ReactionKind::Liquefy | ReactionKind::LiquefyAndExtinguish) => {
                // Phase-change downward melt arrow + water ripple ring
                let col = Color32::from_rgb(76, 196, 255);
                draw_3d_arrow(
                    painter,
                    proj,
                    Vec3::new(0.0, 1.25, 0.0),
                    Vec3::new(0.0, 0.35, 0.0),
                    col,
                    2.0,
                );
                let r = 0.4 + phase * 1.25;
                draw_ground_circle(
                    painter,
                    proj,
                    Vec3::new(0.0, 0.05, 0.0),
                    r,
                    Color32::from_rgba_unmultiplied(76, 196, 255, ((1.0 - phase) * 200.0) as u8),
                    1.6,
                );
            }
            PreviewSubject::Reaction(ReactionKind::Flourish) => {
                // Radiating emerald vitality rings + upward pulse ticks
                let col = Color32::from_rgb(98, 240, 134);
                let r = 0.45 + phase * 1.15;
                draw_ground_circle(
                    painter,
                    proj,
                    Vec3::new(0.0, 0.10, 0.0),
                    r,
                    Color32::from_rgba_unmultiplied(98, 240, 134, ((1.0 - phase) * 210.0) as u8),
                    1.8,
                );
                draw_3d_arrow(
                    painter,
                    proj,
                    Vec3::new(0.0, 0.55, 0.0),
                    Vec3::new(0.0, 1.45, 0.0),
                    col,
                    1.8,
                );
            }
            PreviewSubject::Reaction(ReactionKind::Sow) => {
                // Radial seed scatter arcs onto fertile soil
                let col = Color32::from_rgb(112, 232, 92);
                for i in 0..5 {
                    let ang = (i as f32 / 5.0) * std::f32::consts::TAU + 0.3;
                    let dst = Vec3::new(ang.cos() * 1.05, 0.16, ang.sin() * 1.05);
                    draw_3d_arrow(painter, proj, Vec3::new(0.0, 0.45, 0.0), dst, col.gamma_multiply(0.8), 1.4);
                    if let Some(sp) = proj.project(dst) {
                        painter.circle_filled(sp, 3.5, col);
                    }
                }
            }
            PreviewSubject::Projectile(elem) => {
                // Ballistic trajectory curve from Caster (-1.85) -> TargetDummy (+2.0)
                let col = elem_color32(elem);
                let mut prev: Option<Pos2> = None;
                for s in 0..=18 {
                    let u = s as f32 / 18.0;
                    let x = -1.85 + 3.85 * u;
                    let y = 0.78 + 0.55 * u - 0.85 * u * u;
                    let cur = proj.project(Vec3::new(x, y.max(0.1), 0.0));
                    if s % 2 == 1 {
                        if let (Some(a), Some(b)) = (prev, cur) {
                            painter.line_segment([a, b], Stroke::new(1.8, col));
                        }
                    }
                    prev = cur;
                }
            }
            PreviewSubject::Reaction(ReactionKind::None) => {}
        }
    }

    fn paint_top_formula_ribbon(&self, painter: &egui::Painter, rect: Rect, is_zh: bool) {
        let mut cursor = pos2(rect.left() + 8.0, rect.top() + 8.0);
        let pill_h = 19.0_f32;
        match self.subject {
            PreviewSubject::Reaction(kind) => {
                let (e_target, e_applied, mech_zh, mech_en) = reaction_formula_meta(kind);
                cursor.x = paint_inline_badge(
                    painter,
                    cursor,
                    pill_h,
                    elem_short_label(e_target),
                    elem_color32(e_target),
                ) + 4.0;
                cursor.x = paint_inline_text(painter, cursor, pill_h, "+", theme::TEXT_MUTED) + 4.0;
                cursor.x = paint_inline_badge(
                    painter,
                    cursor,
                    pill_h,
                    elem_short_label(e_applied),
                    elem_color32(e_applied),
                ) + 5.0;
                cursor.x = paint_inline_text(painter, cursor, pill_h, "▶", theme::TEXT_MUTED) + 5.0;
                let [r, g, b] = kind.color_rgb();
                let rcol = Color32::from_rgb(r, g, b);
                let label = format!(
                    "{} · {}",
                    reaction_short_label(kind),
                    if is_zh { mech_zh } else { mech_en }
                );
                paint_inline_badge(painter, cursor, pill_h, &label, rcol);
            }
            PreviewSubject::Projectile(elem) => {
                let col = elem_color32(elem);
                let lbl = if is_zh {
                    format!("画笔蘸取 [{}]  ▶  抛射体弹道  ▶  命中触发", elem_short_label(elem))
                } else {
                    format!("Dip [{}]  ▶  Ballistic Cast  ▶  Impact", elem_short_label(elem))
                };
                paint_inline_badge(painter, cursor, pill_h, &lbl, col);
            }
        }
    }

    fn paint_bottom_logic_strip(&self, painter: &egui::Painter, rect: Rect, is_zh: bool) {
        let mut chips: Vec<(String, Color32)> = Vec::new();
        if let PreviewSubject::Reaction(_) = self.subject {
            let s = &self.last_spec;
            if s.gas_effect_enabled {
                let dur = match s.gas_duration_policy {
                    ReactionEffectDuration::Instant => {
                        if is_zh { "瞬发".into() } else { "Inst".into() }
                    }
                    ReactionEffectDuration::Duration => format!("{:.1}s", s.gas_duration_sec),
                    ReactionEffectDuration::Infinite => "∞".into(),
                };
                let aoe = if s.gas_apply_aoe {
                    format!(" AoE {:.1}m", s.gas_aoe_radius * s.radius_mul)
                } else {
                    String::new()
                };
                chips.push((
                    format!(
                        "GAS: {} {}{:.2} ({dur}{aoe})",
                        s.gas_attribute,
                        s.gas_modifier_op.symbol(),
                        s.gas_magnitude
                    ),
                    Color32::from_rgb(108, 236, 154),
                ));
            }
            if let Some(tag) = s.gas_granted_tags.first() {
                let short = tag.rsplit('.').next().unwrap_or(tag);
                chips.push((format!("+{short}"), Color32::from_rgb(142, 212, 255)));
            }
            if s.blast_strength > 1e-3 {
                chips.push((
                    if is_zh {
                        format!("冲击 {:.1}", s.blast_strength)
                    } else {
                        format!("Blast {:.1}", s.blast_strength)
                    },
                    Color32::from_rgb(255, 168, 86),
                ));
            } else if s.wind_impulse_strength > 1e-3 {
                chips.push((
                    if is_zh {
                        format!("风冲 {:.1}", s.wind_impulse_strength)
                    } else {
                        format!("Wind {:.1}", s.wind_impulse_strength)
                    },
                    Color32::from_rgb(122, 242, 206),
                ));
            } else if s.water_splash_volume > 1e-3 {
                chips.push((
                    if is_zh {
                        format!("水体 {:.2}", s.water_splash_volume)
                    } else {
                        format!("Water {:.2}", s.water_splash_volume)
                    },
                    Color32::from_rgb(76, 196, 255),
                ));
            }
            if !s.audio_event.is_empty() || !s.audio_file.is_empty() {
                chips.push(("SFX ✓".into(), Color32::from_rgb(218, 158, 255)));
            }
            if s.camera_shake_amp > 1e-4 {
                chips.push((
                    format!("CAM {:.2}", s.camera_shake_amp),
                    Color32::from_rgb(255, 132, 148),
                ));
            }
        } else {
            for b in self.pulse_badges.iter().rev().take(3) {
                chips.push((b.label.clone(), b.color));
            }
        }

        let mut x = rect.left() + 8.0;
        let y = rect.bottom() - 24.0;
        let h = 17.0_f32;
        for (txt, col) in chips {
            let next_x = paint_inline_badge(painter, pos2(x, y), h, &txt, col) + 5.0;
            if next_x > rect.right() - 8.0 {
                break;
            }
            x = next_x;
        }
    }
}

/// Draw the dedicated resizable floating Preview Window (`splax_elem_reaction_preview_window`)
/// invoked at the top level of `EditorShell::draw`.
pub fn draw_element_preview_floating_window(
    ctx: &egui::Context,
    host: &EngineHost,
    state: &mut ElementDebugPanelState,
    actions: &mut ElementDebugActions,
) {
    draw_element_preview_floating_window_with_view(
        ctx,
        ElementPreviewHostView::from_host(host),
        &host.element_skill_config,
        state,
        actions,
    );
}

pub fn draw_element_preview_floating_window_with_view(
    ctx: &egui::Context,
    view: ElementPreviewHostView<'_>,
    cfg: &ElementSkillConfig,
    state: &mut ElementDebugPanelState,
    actions: &mut ElementDebugActions,
) {
    if !state.preview.popout_open {
        return;
    }

    let mut open = state.preview.popout_open;
    let desired_subject = match state.sub_tab {
        ElementDebugSubTab::Skills => PreviewSubject::Projectile(state.selected_skill_element),
        _ => PreviewSubject::Reaction(state.selected_reaction),
    };

    egui::Window::new(
        t("elem_debug.preview.window_title") /* Elemental Reaction Live Preview */,
    )
    .id(egui::Id::new("splax_elem_reaction_preview_window"))
    .open(&mut open)
    .resizable(true)
    .collapsible(true)
    .default_pos(pos2(120.0, 90.0))
    .default_size(vec2(560.0, 430.0))
    .min_size(vec2(340.0, 260.0))
    .show(ctx, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 3.0);
            let is_proj_mode = matches!(desired_subject, PreviewSubject::Projectile(_));
            if ui
                .selectable_label(
                    !is_proj_mode,
                    t("elem_debug.preview.mode_reaction") /* Reaction Stage */,
                )
                .clicked()
            {
                state.sub_tab = ElementDebugSubTab::Orchestrator;
            }
            if ui
                .selectable_label(
                    is_proj_mode,
                    t("elem_debug.preview.mode_projectile") /* Projectile Stage */,
                )
                .clicked()
            {
                state.sub_tab = ElementDebugSubTab::Skills;
            }
            ui.separator();
            if !is_proj_mode {
                if ui.small_button("◀").clicked() {
                    let idx = ReactionKind::ACTIVE
                        .iter()
                        .position(|&r| r == state.selected_reaction)
                        .unwrap_or(0);
                    let prev = (idx + ReactionKind::ACTIVE.len() - 1) % ReactionKind::ACTIVE.len();
                    state.selected_reaction = ReactionKind::ACTIVE[prev];
                }
                if ui.small_button("▶").clicked() {
                    let idx = ReactionKind::ACTIVE
                        .iter()
                        .position(|&r| r == state.selected_reaction)
                        .unwrap_or(0);
                    let next = (idx + 1) % ReactionKind::ACTIVE.len();
                    state.selected_reaction = ReactionKind::ACTIVE[next];
                }
                egui::ComboBox::from_id_salt("elem_preview_win_reaction_pick")
                    .selected_text(reaction_short_label(state.selected_reaction))
                    .width(142.0)
                    .show_ui(ui, |ui| {
                        for &rk in &ReactionKind::ACTIVE {
                            ui.selectable_value(
                                &mut state.selected_reaction,
                                rk,
                                reaction_short_label(rk),
                            );
                        }
                    });
            } else {
                if ui.small_button("◀").clicked() {
                    let idx = ElementType::ACTIVE
                        .iter()
                        .position(|&e| e == state.selected_skill_element)
                        .unwrap_or(0);
                    let prev = (idx + ElementType::ACTIVE.len() - 1) % ElementType::ACTIVE.len();
                    state.selected_skill_element = ElementType::ACTIVE[prev];
                }
                if ui.small_button("▶").clicked() {
                    let idx = ElementType::ACTIVE
                        .iter()
                        .position(|&e| e == state.selected_skill_element)
                        .unwrap_or(0);
                    let next = (idx + 1) % ElementType::ACTIVE.len();
                    state.selected_skill_element = ElementType::ACTIVE[next];
                }
                egui::ComboBox::from_id_salt("elem_preview_win_elem_pick")
                    .selected_text(elem_short_label(state.selected_skill_element))
                    .width(96.0)
                    .show_ui(ui, |ui| {
                        for &el in &ElementType::ACTIVE {
                            ui.selectable_value(
                                &mut state.selected_skill_element,
                                el,
                                elem_short_label(el),
                            );
                        }
                    });
            }
        });
        ui.add_space(3.0);

        let cur_subject = match state.sub_tab {
            ElementDebugSubTab::Skills => PreviewSubject::Projectile(state.selected_skill_element),
            _ => PreviewSubject::Reaction(state.selected_reaction),
        };
        state.preview.draw_viewport_with_view(
            ui,
            view,
            cfg,
            cur_subject,
            None,
            true,
            actions,
        );
    });

    state.preview.popout_open = open;
}

// ── Rendering & Vector Diagram Helpers ──────────────────────────────────────

fn reaction_formula_meta(kind: ReactionKind) -> (ElementType, ElementType, &'static str, &'static str) {
    match kind {
        ReactionKind::Explode => (ElementType::Fire, ElementType::Lightning, "范围爆破冲击", "AoE Blast"),
        ReactionKind::BurnLevel1 => (ElementType::Grass, ElementType::Fire, "引燃蔓延", "Ignite Spread"),
        ReactionKind::BurnLevel2 => (ElementType::Fire, ElementType::Grass, "助燃烈焰", "Flare Up"),
        ReactionKind::Diffuse => (ElementType::Fire, ElementType::Wind, "顺风飞跃扩散", "Downwind Leap"),
        ReactionKind::Conduct => (ElementType::Water, ElementType::Lightning, "链式 BFS 传导", "Chain BFS"),
        ReactionKind::Evaporate => (ElementType::Water, ElementType::Fire, "升腾蒸汽云", "Rising Steam"),
        ReactionKind::Extinguish => (ElementType::Fire, ElementType::Water, "降温熄灭", "Quench Fire"),
        ReactionKind::Frost => (ElementType::Earth, ElementType::Ice, "覆霜减速", "Frost Slow"),
        ReactionKind::Freeze => (ElementType::Ice, ElementType::Water, "结晶封冻", "Crystal Lock"),
        ReactionKind::Liquefy => (ElementType::Ice, ElementType::Fire, "融化水滩", "Melt Pool"),
        ReactionKind::LiquefyAndExtinguish => (ElementType::Fire, ElementType::Ice, "互抵融灭", "Melt & Quench"),
        ReactionKind::Flourish => (ElementType::Grass, ElementType::Water, "生机回复", "Vitality HoT"),
        ReactionKind::Sow => (ElementType::Earth, ElementType::Grass, "衍生草芽", "Sprout Growth"),
        ReactionKind::None => (ElementType::Default, ElementType::Default, "无", "None"),
    }
}

#[inline]
fn filmic_srgb_u8(x: f32) -> u8 {
    let v = x.max(0.0);
    // ACES-inspired soft shoulder curve
    let mapped = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
    let srgb = mapped.clamp(0.0, 1.0).powf(1.0 / 2.2);
    (srgb * 255.0).round() as u8
}

#[allow(clippy::too_many_arguments)]
fn raster_hdr_glow_line(
    buf: &mut [[f32; 3]],
    w: usize,
    h: usize,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    halo: [f32; 3],
    core: [f32; 3],
) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs()).ceil().clamp(1.0, 260.0) as i32;
    for s in 0..=steps {
        let u = s as f32 / steps as f32;
        let cx = (x0 + dx * u).round() as i32;
        let cy = (y0 + dy * u).round() as i32;
        for oy in -2..=2 {
            let py = cy + oy;
            if py < 0 || py >= h as i32 {
                continue;
            }
            for ox in -2..=2 {
                let px = cx + ox;
                if px < 0 || px >= w as i32 {
                    continue;
                }
                let d2 = (ox * ox + oy * oy) as f32;
                let idx = py as usize * w + px as usize;
                if d2 <= 0.5 {
                    buf[idx][0] += core[0];
                    buf[idx][1] += core[1];
                    buf[idx][2] += core[2];
                } else if d2 <= 4.5 {
                    let att = (-d2 * 0.55).exp() * 0.55;
                    buf[idx][0] += halo[0] * att;
                    buf[idx][1] += halo[1] * att;
                    buf[idx][2] += halo[2] * att;
                }
            }
        }
    }
}

fn draw_mode_pill(
    painter: &egui::Painter,
    rect: Rect,
    text: &str,
    accent: Color32,
    hovered: bool,
) {
    let g = painter.layout_no_wrap(text.to_string(), FontId::proportional(10.0), accent);
    let pad = vec2(12.0, 5.0);
    let pill = Rect::from_min_size(
        pos2(rect.right() - g.size().x - pad.x - 8.0, rect.top() + 7.0),
        g.size() + pad,
    );
    painter.rect_filled(
        pill,
        CornerRadius::same(10),
        Color32::from_rgba_unmultiplied(12, 18, 28, if hovered { 232 } else { 196 }),
    );
    painter.rect_stroke(
        pill,
        CornerRadius::same(10),
        Stroke::new(
            1.0,
            Color32::from_rgba_unmultiplied(
                accent.r(),
                accent.g(),
                accent.b(),
                if hovered { 215 } else { 125 },
            ),
        ),
        egui::StrokeKind::Inside,
    );
    painter.galley(pill.min + vec2(6.0, 2.5), g, accent);
}

fn paint_inline_badge(
    painter: &egui::Painter,
    origin: Pos2,
    height: f32,
    text: &str,
    col: Color32,
) -> f32 {
    let g = painter.layout_no_wrap(text.to_string(), FontId::proportional(10.0), col);
    let w = g.size().x + 10.0;
    let r = Rect::from_min_size(origin, vec2(w, height));
    painter.rect_filled(
        r,
        CornerRadius::same(3),
        Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 30),
    );
    painter.rect_stroke(
        r,
        CornerRadius::same(3),
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 140)),
        egui::StrokeKind::Inside,
    );
    painter.galley(
        pos2(r.left() + 5.0, r.center().y - g.size().y * 0.5),
        g,
        col,
    );
    r.right()
}

fn paint_inline_text(
    painter: &egui::Painter,
    origin: Pos2,
    height: f32,
    text: &str,
    col: Color32,
) -> f32 {
    let g = painter.layout_no_wrap(text.to_string(), FontId::proportional(10.5), col);
    let w = g.size().x;
    painter.galley(
        pos2(origin.x, origin.y + (height - g.size().y) * 0.5),
        g,
        col,
    );
    origin.x + w
}

fn draw_3d_arrow(
    painter: &egui::Painter,
    proj: &Projector,
    from: Vec3,
    to: Vec3,
    color: Color32,
    width: f32,
) {
    let (Some(a), Some(b)) = (proj.project(from), proj.project(to)) else {
        return;
    };
    let d = b - a;
    if d.length_sq() < 9.0 {
        return;
    }
    painter.line_segment([a, b], Stroke::new(width, color));
    let dir = d.normalized();
    let n = vec2(-dir.y, dir.x);
    let head = 6.5_f32;
    painter.line_segment([b, b - dir * head + n * (head * 0.55)], Stroke::new(width, color));
    painter.line_segment([b, b - dir * head - n * (head * 0.55)], Stroke::new(width, color));
}

fn draw_ground_circle(
    painter: &egui::Painter,
    proj: &Projector,
    center: Vec3,
    radius: f32,
    color: Color32,
    width: f32,
) {
    let segs = 32usize;
    let mut prev: Option<Pos2> = None;
    for i in 0..=segs {
        let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let pt = center + Vec3::new(ang.cos() * radius, 0.0, ang.sin() * radius);
        let cur = proj.project(pt);
        if let (Some(a), Some(b)) = (prev, cur) {
            painter.line_segment([a, b], Stroke::new(width, color));
        }
        prev = cur;
    }
}

fn draw_ground_circle_dashed(
    painter: &egui::Painter,
    proj: &Projector,
    center: Vec3,
    radius: f32,
    color: Color32,
    width: f32,
    segs: usize,
) {
    let mut prev: Option<Pos2> = None;
    for i in 0..=segs {
        let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let pt = center + Vec3::new(ang.cos() * radius, 0.0, ang.sin() * radius);
        let cur = proj.project(pt);
        if i % 2 == 1 {
            if let (Some(a), Some(b)) = (prev, cur) {
                painter.line_segment([a, b], Stroke::new(width, color));
            }
        }
        prev = cur;
    }
}

fn build_sandbox_world() -> GameWorld {
    let mut reg = ComponentRegistry::with_core_components();
    reg.register(
        TypedComponent::<ElementalComp>::new("elemental", "Elemental", "Gameplay", "⚗")
            .with_sanitize(ElementalComp::sanitize)
            .with_reset_runtime(ElementalComp::reset_runtime),
    );
    reg.register(
        TypedComponent::<ElementBrushComp>::new("element_brush", "ElementBrush", "Gameplay", "🖌")
            .with_sanitize(ElementBrushComp::sanitize)
            .with_reset_runtime(ElementBrushComp::reset_runtime),
    );
    reg.register(TypedComponent::<AbilitySystemComp>::new(
        "ability_system",
        "AbilitySystem",
        "Gameplay",
        "⚡",
    ));
    reg.register(TypedComponent::<ProceduralSdfComp>::new(
        "sdf",
        "ProceduralSdf",
        "Geometry",
        "🧊",
    ));
    reg.register(TypedComponent::<PixelMaterialComp>::new(
        "material",
        "PixelMaterial",
        "Rendering",
        "🎨",
    ));
    GameWorld::with_registry(SceneMeta::default(), Arc::new(reg))
}

fn sandbox_raycast(
    world: &GameWorld,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    exclude_caster: Option<EntityId>,
) -> Option<engine_element::ElementalRayHit> {
    let mut best: Option<engine_element::ElementalRayHit> = None;
    for &id in world.entity_ids() {
        if Some(id) == exclude_caster {
            continue;
        }
        let active = world
            .get_comp::<EffectiveActive>(id)
            .map(|a| a.0)
            .unwrap_or(true);
        if !active || world.get_comp::<ElementalComp>(id).is_none() {
            continue;
        }
        let center = entity_world_pos(world, id);
        let radius = 0.56_f32;
        let oc = origin - center;
        let b = oc.dot(dir);
        let c = oc.length_squared() - radius * radius;
        let disc = b * b - c;
        if disc >= 0.0 {
            let t_hit = -b - disc.sqrt();
            if t_hit >= 0.0 && t_hit <= max_dist {
                if best.map(|cur| t_hit < cur.distance).unwrap_or(true) {
                    let pt = origin + dir * t_hit;
                    best = Some(engine_element::ElementalRayHit {
                        entity: id,
                        point: pt,
                        normal: (pt - center).normalize_or_zero(),
                        distance: t_hit,
                    });
                }
            }
        }
    }
    best
}

/// Deterministic configuration fingerprint independent of `HashMap` iteration order.
fn hash_skill_config(cfg: &ElementSkillConfig) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    if let Ok(s) = ron::to_string(&cfg.dip_feedback) {
        s.hash(&mut h);
    }
    if let Ok(s) = ron::to_string(&cfg.reactions) {
        s.hash(&mut h);
    }
    if let Ok(s) = ron::to_string(&cfg.matrix_overrides) {
        s.hash(&mut h);
    }
    for &elem in &ElementType::ALL {
        if let Some(prof) = cfg.projectiles.get(&elem) {
            elem.hash(&mut h);
            if let Ok(s) = ron::to_string(prof) {
                s.hash(&mut h);
            }
        }
    }
    h.finish()
}
