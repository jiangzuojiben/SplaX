//! Dedicated Interactive 3D Elemental Reaction & Projectile Preview Viewport (`ElementReactionPreview`).
//!
//! Runs a completely isolated, zero-side-effect headless sandbox (`GameWorld` + `ElementalRuntimeState`
//! + `VfxSimulator` + `AbilitySystemComp`) inside Studio — working identically in **Edit mode** and
//! **Play mode** with zero mutation of the main scene!
//!
//! Renders:
//! - Interactive 3D perspective studio stage (LMB drag orbit, RMB pan, Scroll zoom, auto-orbit, live camera shake!)
//! - Tailored mini-scenes per `ReactionKind` (e.g. 3-node Conduct chain with jagged 3D lightning arcs,
//!   Explode brazier + destructible + AoE Combat Dummy, Diffuse wind gap-leap embers, Burn spread,
//!   Evaporate rising steam, Frost/Freeze ice crystals, Liquefy water splash, Sow sprouting grass, Flourish glow)
//!   AND live Projectile / Brush Dip stream preview for `ElementProjectileProfile`!
//! - Real `VfxSimulator` splats (`build_overlay_splats`), 3D jagged lightning bolts (`lightning_bolts`),
//!   bouncing micro-debris chunks, expanding shockwave/blast/AoE/wind rings, floating GAS HP & Integrity bars,
//!   live GAS active tag chips, floating damage/heal delta numbers, and SFX/Rumble/Hook trigger badges!
//! - Supports BOTH embedded display inside the Elemental Workbench AND a dedicated resizable floating
//!   `egui::Window` (`splax_elem_reaction_preview_window`)!

use crate::element_debug_panel::{
    ElementDebugActions, ElementDebugPanelState, ElementDebugSubTab, elem_color32,
    elem_short_label, reaction_short_label,
};
use crate::gizmos::Projector;
use crate::i18n::{t, tf};
use crate::theme;
use egui::{Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Vec2, pos2, vec2};
use engine_core::camera::{OrbitCamera, ProjectionMode};
use engine_ecs::components::{Active, EffectiveActive, EntityId, Name, Transform};
use engine_ecs::registry::{ComponentRegistry, TypedComponent};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_element::{
    ElementBrushComp, ElementSkillConfig, ElementType, ElementalComp, ElementalRuntimeState,
    ElementalStepOutput, ReactionKind, apply_element_to_entity, brush_dip,
    entity_world_pos, init_elemental_world_for_play, spawn_element_projectile_burst,
    step_elemental_world, trigger_reaction_preview,
};
use engine_gas::AbilitySystemComp;
use engine_runtime::host::EngineHost;
use engine_splat::sdf::SdfShape;
use engine_splat::types::unpack_rgb_ramp;
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use engine_vfs::Vfs;
use engine_vfx::VfxSimulator;
use glam::Vec3;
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PreviewSubject {
    Reaction(ReactionKind),
    Projectile(ElementType),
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

/// Self-contained 3D sandbox state for previewing elemental reactions & projectiles live.
pub struct ElementReactionPreview {
    world: GameWorld,
    elem_state: ElementalRuntimeState,
    vfx: VfxSimulator,
    camera: OrbitCamera,
    camera_shake: Option<(f32, f32, f32, f32)>,
    pub subject: PreviewSubject,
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
    last_config_hash: u64,
    last_subject: Option<PreviewSubject>,
    prev_hp_map: HashMap<EntityId, f32>,
    rings: Vec<ExpandingRing>,
    popups: Vec<FloatingPopup>,
    pulse_badges: Vec<PulseBadge>,
    last_presentation_summary: String,
    stage_wind_dir: Option<Vec3>,
    stage_blast_radius: f32,
    stage_aoe_radius: f32,
    stage_wind_radius: f32,
}

impl std::fmt::Debug for ElementReactionPreview {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ElementReactionPreview")
            .field("subject", &self.subject)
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
        cam.distance = 6.2;
        cam.yaw = 0.52;
        cam.pitch = 0.42;
        cam.fov_y_deg = 42.0;

        Self {
            world: build_sandbox_world(),
            elem_state: ElementalRuntimeState::new(),
            vfx: VfxSimulator::default(),
            camera: cam,
            camera_shake: None,
            subject: PreviewSubject::Reaction(ReactionKind::Explode),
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
            last_config_hash: 0,
            last_subject: None,
            prev_hp_map: HashMap::new(),
            rings: Vec::new(),
            popups: Vec::new(),
            pulse_badges: Vec::new(),
            last_presentation_summary: String::new(),
            stage_wind_dir: None,
            stage_blast_radius: 0.0,
            stage_aoe_radius: 0.0,
            stage_wind_radius: 0.0,
        }
    }

    pub fn reset_camera(&mut self) {
        self.camera.target = Vec3::new(0.0, 0.55, 0.0);
        self.camera.distance = 6.2;
        self.camera.yaw = 0.52;
        self.camera.pitch = 0.42;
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
        self.setup_and_fire(view, cfg, actions);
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
        let needs_rebuild = !self.initialized
            || self.last_subject != Some(desired_subject)
            || self.last_config_hash != cfg_hash;

        self.subject = desired_subject;
        if needs_rebuild {
            self.last_config_hash = cfg_hash;
            self.last_subject = Some(desired_subject);
            self.setup_and_fire(view, cfg, actions);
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
        self.consume_elemental_output(view, elem_out, actions);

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

        // Auto-loop cycle
        let cycle_len = match self.subject {
            PreviewSubject::Reaction(ReactionKind::BurnLevel1 | ReactionKind::BurnLevel2) => 4.2,
            PreviewSubject::Reaction(ReactionKind::Diffuse) => 3.6,
            PreviewSubject::Projectile(_) => 2.6,
            _ => DEFAULT_LOOP_INTERVAL_SEC,
        };
        if self.auto_loop && self.elapsed_cycle >= cycle_len {
            self.setup_and_fire(view, cfg, actions);
        }
    }

    fn setup_and_fire(
        &mut self,
        view: ElementPreviewHostView<'_>,
        cfg: &ElementSkillConfig,
        actions: &mut ElementDebugActions,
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
                self.build_projectile_stage(elem, cfg, &mut out);
            }
        }

        self.consume_elemental_output(view, out, actions);
        self.detect_hp_popups();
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
        // Snapshot initial HP *before* triggering the reaction so instant damage/heal popups fire immediately!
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
            // If user remapped the canonical matrix pair away from `kind`, still preview `kind`'s spec directly!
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
                    emissive_intensity: 0.45,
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
            ElementalComp::preset(elem).with_wind_carrier(true).with_solidified(true),
            None,
        );

        // Pick a reactive target element so landing projectiles also showcase a reaction!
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

        // Trigger dip absorption orbs into the caster
        let _ = brush_dip(&mut self.world, &mut self.elem_state, caster, dip_src, None, out);

        // Launch a burst of elemental projectiles across the stage toward TargetDummy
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

        // 6. Preview Camera Shake!
        for sh in &elem_out.camera_shakes {
            let replace = match self.camera_shake {
                None => true,
                Some((cur, rem, _, _)) => sh.amplitude >= cur || rem <= 0.02,
            };
            if replace {
                self.camera_shake = Some((sh.amplitude, sh.duration, sh.duration, sh.frequency));
            }
            self.pulse_badges.push(PulseBadge {
                label: format!("CAM SHAKE {:.2}", sh.amplitude),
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
            if self.audition_audio {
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
                        label: format!("LUAU HOOK: {hook}"),
                        color: Color32::from_rgb(122, 238, 178),
                        remaining_sec: 1.4,
                    });
                }
            }
        }
    }

    /// Draw the interactive 3D preview toolbar + viewport canvas (works both embedded and popped out!).
    /// Pass `Some(h)` for a fixed-height embedded viewport, or `None` inside a resizable window to
    /// fill the exact remaining height after the toolbar with zero layout drift.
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

        // ── Preview Playback & Camera Control Strip ──
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 3.0);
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

            // Speed pills (0.25x / 0.5x / 1.0x)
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
            ui.checkbox(
                &mut self.show_gas_hud,
                t("elem_debug.preview.gas_hud") /* GAS HUD */,
            );
            ui.checkbox(
                &mut self.show_radius_guides,
                t("elem_debug.preview.rings") /* Rings */,
            );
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

        // ── 3D Interactive Viewport Canvas ──
        let w = ui.available_width().clamp(160.0, 2400.0);
        let h = match height {
            Some(fixed) => fixed.max(140.0),
            None => ui.available_height().clamp(160.0, 2000.0),
        };
        let (rect, resp) = ui.allocate_exact_size(vec2(w, h), Sense::click_and_drag());

        // Interactive Orbit / Pan / Zoom camera controls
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
                self.camera.distance = (self.camera.distance * (1.0 - scroll * 0.0018)).clamp(2.2, 16.0);
            }
        }
        if resp.double_clicked() {
            self.replay_with_view(view, cfg, actions);
        }

        self.paint_sandbox_3d(ui, rect);
    }

    fn paint_sandbox_3d(&self, ui: &egui::Ui, rect: Rect) {
        let painter = ui.painter_at(rect);

        // 1. Dark Studio Backdrop
        painter.rect_filled(rect, CornerRadius::same(4), Color32::from_rgb(13, 16, 22));
        // Subtle vignette horizon band
        let horizon_rect = Rect::from_min_max(
            pos2(rect.left(), rect.top() + rect.height() * 0.45),
            rect.max,
        );
        painter.rect_filled(
            horizon_rect,
            CornerRadius::ZERO,
            Color32::from_rgba_unmultiplied(24, 30, 42, 70),
        );

        // Apply live preview camera shake offset!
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

        let cam_eye = eff_cam.eye_position();
        let vw = rect.width().round().max(1.0) as u32;
        let vh = rect.height().round().max(1.0) as u32;
        let proj = Projector::new(&eff_cam, rect, vw, vh);
        let focal = (rect.height() * 0.5) / (eff_cam.fov_y_deg.to_radians() * 0.5).tan().max(0.1);

        // 2. 3D Perspective Studio Ground Grid (y = 0)
        let grid_extent = 4;
        for i in -grid_extent..=grid_extent {
            let f = i as f32;
            let col = if i == 0 {
                Color32::from_rgba_unmultiplied(92, 110, 140, 110)
            } else {
                Color32::from_rgba_unmultiplied(64, 74, 92, 58)
            };
            if let (Some(a), Some(b)) = (
                proj.project(Vec3::new(f, 0.0, -grid_extent as f32)),
                proj.project(Vec3::new(f, 0.0, grid_extent as f32)),
            ) {
                painter.line_segment([a, b], Stroke::new(1.0_f32, col));
            }
            if let (Some(a), Some(b)) = (
                proj.project(Vec3::new(-grid_extent as f32, 0.0, f)),
                proj.project(Vec3::new(grid_extent as f32, 0.0, f)),
            ) {
                painter.line_segment([a, b], Stroke::new(1.0_f32, col));
            }
        }

        // 3. Static Radius Guide Rings (Blast / AoE GAS / Wind) + Expanding Shockwave Rings
        if self.show_radius_guides {
            if self.stage_blast_radius > 0.1 {
                draw_ground_circle(
                    &painter,
                    &proj,
                    Vec3::new(0.0, 0.02, 0.0),
                    self.stage_blast_radius,
                    Color32::from_rgba_unmultiplied(255, 110, 80, 120),
                    1.3_f32,
                );
            }
            if self.stage_aoe_radius > 0.1 {
                draw_ground_circle(
                    &painter,
                    &proj,
                    Vec3::new(0.0, 0.03, 0.0),
                    self.stage_aoe_radius,
                    Color32::from_rgba_unmultiplied(110, 232, 152, 110),
                    1.2_f32,
                );
            }
            if self.stage_wind_radius > 0.1 {
                draw_ground_circle(
                    &painter,
                    &proj,
                    Vec3::new(0.0, 0.04, 0.0),
                    self.stage_wind_radius,
                    Color32::from_rgba_unmultiplied(128, 240, 206, 95),
                    1.0_f32,
                );
            }
        }
        for ring in &self.rings {
            let t_norm = (ring.age / ring.ttl.max(0.05)).clamp(0.0, 1.0);
            let cur_r = (0.18 + ring.max_radius * t_norm.sqrt()).max(0.1);
            let alpha = ((1.0 - t_norm) * 210.0) as u8;
            let [r, g, b] = ring.color;
            draw_ground_circle(
                &painter,
                &proj,
                Vec3::new(ring.center.x, 0.05 + t_norm * 0.15, ring.center.z),
                cur_r,
                Color32::from_rgba_unmultiplied(r, g, b, alpha),
                if ring.filled { 2.6_f32 } else { 1.8_f32 },
            );
        }

        // Wind direction animated streamlines (for Diffuse)
        if let Some(wdir) = self.stage_wind_dir {
            let wcol = Color32::from_rgba_unmultiplied(124, 238, 198, 150);
            for lane in -1_i32..=1 {
                let z = (lane as f32) * 0.75;
                let phase = ((self.total_sim_time * 2.2 + (lane as f32) * 0.37) % 1.0) * 3.8 - 1.9;
                let a = Vec3::new(phase, 0.55 + (lane.abs() as f32) * 0.15, z);
                let b = a + wdir * 0.95;
                if let (Some(pa), Some(pb)) = (proj.project(a), proj.project(b)) {
                    painter.line_segment([pa, pb], Stroke::new(1.6_f32, wcol));
                }
            }
        }

        // 4. Collect depth-sorted draw items: ECS Entities + Real VfxSimulator Overlay Splats!
        enum DrawItem {
            Entity {
                depth: f32,
                pos: Vec3,
                radius: f32,
                color: [u8; 3],
                emissive: f32,
                opacity: f32,
                is_cone: bool,
                is_flat: bool,
                is_box: bool,
                secondary: Option<ElementType>,
                burning: u8,
                flourishing: bool,
            },
            Splat {
                depth: f32,
                pos: Vec3,
                radius: f32,
                rgb: [u8; 3],
                alpha: u8,
            },
        }
        let mut draw_list: Vec<DrawItem> = Vec::with_capacity(256);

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
            let pos = entity_world_pos(&self.world, id);
            let tr_scale = self
                .world
                .get_comp::<Transform>(id)
                .map(|tr| (tr.scale[0] + tr.scale[1] + tr.scale[2]) / 3.0)
                .unwrap_or(1.0)
                .clamp(0.1, 5.0);
            let (base_r, is_cone, is_flat, is_box) = self
                .world
                .get_comp::<ProceduralSdfComp>(id)
                .map(|s| match s.shape {
                    SdfShape::Sphere { radius } => (radius, false, false, false),
                    SdfShape::Ellipsoid { radii } => {
                        ((radii[0] + radii[1] + radii[2]) / 3.0, false, false, false)
                    }
                    SdfShape::Cone { radius, height } => (radius.max(height * 0.45), true, false, false),
                    SdfShape::RoundedCone { r1, height, .. } => {
                        (r1.max(height * 0.4), true, false, false)
                    }
                    SdfShape::Cylinder { radius, half_height } => {
                        (radius, false, half_height < radius * 0.45, false)
                    }
                    SdfShape::RoundBox { half_extents, .. } => {
                        let m = half_extents[0].max(half_extents[2]);
                        (m, false, half_extents[1] < m * 0.35, true)
                    }
                    SdfShape::HexPrism { radius, half_height } => {
                        (radius.max(half_height * 0.7), false, false, true)
                    }
                    SdfShape::Capsule { radius, half_height } => {
                        ((radius + half_height) * 0.65, false, false, false)
                    }
                    SdfShape::SplineTube { ref radii, .. } => (
                        radii.iter().copied().fold(0.14_f32, f32::max) * 1.6,
                        false,
                        false,
                        false,
                    ),
                    _ => (0.35, false, false, false),
                })
                .unwrap_or((0.32, false, false, false));

            let mat = self.world.get_comp::<PixelMaterialComp>(id);
            let color = mat.as_ref().map(|m| m.color).unwrap_or([180, 190, 205]);
            let emissive = mat.as_ref().map(|m| m.emissive_intensity).unwrap_or(0.0);
            let opacity = mat.as_ref().map(|m| m.opacity).unwrap_or(1.0);
            let elem = self.world.get_comp::<ElementalComp>(id);
            let secondary = elem.as_ref().and_then(|e| e.secondary);
            let burning = elem.as_ref().map(|e| e.effective_burn_level()).unwrap_or(0);
            let flourishing = elem
                .as_ref()
                .map(|e| e.flourishing_remaining_sec > 0.0)
                .unwrap_or(false);

            draw_list.push(DrawItem::Entity {
                depth: cam_eye.distance(pos),
                pos,
                radius: (base_r * tr_scale).clamp(0.06, 2.2),
                color,
                emissive,
                opacity,
                is_cone,
                is_flat,
                is_box,
                secondary,
                burning,
                flourishing,
            });
        }

        // Extract REAL VfxSimulator splats (fireball, steam, frost shards, sparks, leaves, bouncing debris!)
        let overlay = self
            .vfx
            .build_overlay_splats(None, 0, 0, &[], self.total_sim_time);
        let max_draw_splats = 900usize;
        let stride = (overlay.splats.len() / max_draw_splats).max(1);
        for (idx, s) in overlay.splats.iter().enumerate() {
            if idx % stride != 0 {
                continue;
            }
            let pos = s.position();
            if !pos.is_finite() {
                continue;
            }
            let (rgb, _) = unpack_rgb_ramp(s.cov0_color[3]);
            let cov = s.cov3d();
            let trace = (cov[0] + cov[3] + cov[5]).max(1e-6);
            let radius = (trace / 3.0).sqrt().clamp(0.025, 0.55);
            let alpha = (s.pos_density[3].clamp(0.08, 1.0) * 235.0) as u8;
            draw_list.push(DrawItem::Splat {
                depth: cam_eye.distance(pos),
                pos,
                radius,
                rgb,
                alpha,
            });
        }

        // Sort back-to-front (painter's algorithm)
        draw_list.sort_by(|a, b| {
            let da = match a {
                DrawItem::Entity { depth, .. } | DrawItem::Splat { depth, .. } => *depth,
            };
            let db = match b {
                DrawItem::Entity { depth, .. } | DrawItem::Splat { depth, .. } => *depth,
            };
            db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
        });

        for item in &draw_list {
            match *item {
                DrawItem::Entity {
                    depth,
                    pos,
                    radius,
                    color,
                    emissive,
                    opacity,
                    is_cone,
                    is_flat,
                    is_box,
                    secondary,
                    burning,
                    flourishing,
                } => {
                    let Some(sp) = proj.project(pos) else {
                        continue;
                    };
                    let px_r = (radius * focal / depth.max(0.25)).clamp(3.0, 74.0);
                    let alpha = (opacity.clamp(0.15, 1.0) * 245.0) as u8;
                    let fill = Color32::from_rgba_unmultiplied(color[0], color[1], color[2], alpha);

                    // Contact shadow on ground y = 0
                    if let Some(sh_p) = proj.project(Vec3::new(pos.x, 0.01, pos.z)) {
                        let sh_r = (px_r * 0.85).clamp(3.0, 56.0);
                        painter.rect_filled(
                            Rect::from_center_size(sh_p, vec2(sh_r * 1.9, sh_r * 0.65)),
                            CornerRadius::same((sh_r * 0.32) as u8),
                            Color32::from_rgba_unmultiplied(0, 0, 0, 88),
                        );
                    }

                    // Emissive / Burn / Flourish outer bloom halo
                    let glow = emissive.max(if burning >= 2 {
                        1.7
                    } else if burning == 1 {
                        1.0
                    } else if flourishing {
                        1.1
                    } else {
                        0.0
                    });
                    if glow > 0.15 {
                        let g_alpha = ((glow * 48.0).clamp(18.0, 120.0)) as u8;
                        painter.circle_filled(
                            sp,
                            px_r * (1.28 + (glow * 0.14).min(0.45)),
                            Color32::from_rgba_unmultiplied(color[0], color[1], color[2], g_alpha),
                        );
                    }

                    // 3D-styled silhouette
                    if is_flat {
                        let r_rect = Rect::from_center_size(sp, vec2(px_r * 2.1, px_r * 0.78));
                        painter.rect_filled(r_rect, CornerRadius::same((px_r * 0.35) as u8), fill);
                        painter.rect_stroke(
                            r_rect,
                            CornerRadius::same((px_r * 0.35) as u8),
                            Stroke::new(
                                1.2_f32,
                                Color32::from_rgba_unmultiplied(255, 255, 255, 72),
                            ),
                            egui::StrokeKind::Inside,
                        );
                    } else if is_cone {
                        let tip = pos2(sp.x, sp.y - px_r * 1.15);
                        let bl = pos2(sp.x - px_r * 0.85, sp.y + px_r * 0.65);
                        let br = pos2(sp.x + px_r * 0.85, sp.y + px_r * 0.65);
                        painter.add(egui::Shape::convex_polygon(
                            vec![tip, br, bl],
                            fill,
                            Stroke::new(
                                1.1_f32,
                                Color32::from_rgba_unmultiplied(255, 255, 255, 65),
                            ),
                        ));
                    } else if is_box {
                        let r_rect = Rect::from_center_size(sp, vec2(px_r * 1.72, px_r * 1.56));
                        painter.rect_filled(r_rect, CornerRadius::same(4), fill);
                        // Top highlight bevel
                        let hi = Rect::from_min_max(
                            r_rect.min,
                            pos2(r_rect.right(), r_rect.top() + r_rect.height() * 0.34),
                        );
                        painter.rect_filled(
                            hi,
                            CornerRadius::same(3),
                            Color32::from_rgba_unmultiplied(255, 255, 255, 42),
                        );
                        painter.rect_stroke(
                            r_rect,
                            CornerRadius::same(4),
                            Stroke::new(
                                1.2_f32,
                                Color32::from_rgba_unmultiplied(255, 255, 255, 76),
                            ),
                            egui::StrokeKind::Inside,
                        );
                    } else {
                        painter.circle_filled(sp, px_r, fill);
                        // Specular studio highlight
                        painter.circle_filled(
                            sp + vec2(-px_r * 0.28, -px_r * 0.28),
                            (px_r * 0.34).max(1.5),
                            Color32::from_rgba_unmultiplied(255, 255, 255, 72),
                        );
                    }

                    // Secondary element coating ring (e.g. Frost Ice, Conduct Lightning, Burning Fire)
                    if let Some(sec) = secondary {
                        let sc = elem_color32(sec);
                        painter.circle_stroke(sp, px_r + 3.0, Stroke::new(2.0_f32, sc));
                    }
                }
                DrawItem::Splat {
                    depth,
                    pos,
                    radius,
                    rgb,
                    alpha,
                } => {
                    let Some(sp) = proj.project(pos) else {
                        continue;
                    };
                    let px_r = (radius * focal / depth.max(0.25)).clamp(1.6, 36.0);
                    // Outer soft Gaussian falloff + crisp bright core
                    painter.circle_filled(
                        sp,
                        px_r * 1.35,
                        Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], alpha / 3),
                    );
                    painter.circle_filled(
                        sp,
                        px_r * 0.78,
                        Color32::from_rgba_unmultiplied(rgb[0], rgb[1], rgb[2], alpha),
                    );
                }
            }
        }

        // 5. Real 3D Jagged Lightning Bolts (`vfx.lightning_bolts`) on top with electric bloom!
        for bolt in &self.vfx.lightning_bolts {
            let fade = (1.0 - bolt.age / bolt.ttl.max(0.05)).clamp(0.0, 1.0);
            let outer_col =
                Color32::from_rgba_unmultiplied(196, 128, 255, (fade * 145.0) as u8);
            let core_col =
                Color32::from_rgba_unmultiplied(244, 232, 255, (fade * 255.0) as u8);
            for &(a, b, _w) in &bolt.segments {
                if let (Some(pa), Some(pb)) = (proj.project(a), proj.project(b)) {
                    painter.line_segment([pa, pb], Stroke::new(4.2_f32, outer_col));
                    painter.line_segment([pa, pb], Stroke::new(1.8_f32, core_col));
                }
            }
        }

        // 6. Floating GAS HUD Overlays (HP bars + Active GAS Tags + Entity Names)
        if self.show_gas_hud {
            for &id in self.world.entity_ids() {
                let active = self
                    .world
                    .get_comp::<EffectiveActive>(id)
                    .map(|a| a.0)
                    .unwrap_or(true);
                if !active {
                    continue;
                }
                let Some(asc) = self.world.get_comp::<AbilitySystemComp>(id) else {
                    continue;
                };
                let name = self
                    .world
                    .get_comp::<Name>(id)
                    .map(|n| n.0.clone())
                    .unwrap_or_default();
                if name.starts_with("__") {
                    continue;
                }
                let pos = entity_world_pos(&self.world, id) + Vec3::new(0.0, 1.05, 0.0);
                let Some(sp) = proj.project(pos) else {
                    continue;
                };
                if !rect.contains(sp) {
                    continue;
                }

                let snap = asc.inspect_snapshot();
                let mut cursor_y = sp.y;

                // HP bar
                if let Some(&(_, hp)) = snap.attributes.get("Health") {
                    let max_hp = snap
                        .attributes
                        .get("MaxHealth")
                        .map(|&(_, m)| m)
                        .unwrap_or(100.0)
                        .max(1.0);
                    let frac = (hp / max_hp).clamp(0.0, 1.0);
                    let bar_w = 64.0_f32;
                    let bar_h = 6.0_f32;
                    let bar_rect =
                        Rect::from_center_size(pos2(sp.x, cursor_y), vec2(bar_w, bar_h));
                    painter.rect_filled(
                        bar_rect,
                        CornerRadius::same(2),
                        Color32::from_rgba_unmultiplied(12, 16, 22, 210),
                    );
                    let fill_rect = Rect::from_min_max(
                        bar_rect.min,
                        pos2(bar_rect.left() + bar_w * frac, bar_rect.bottom()),
                    );
                    let hp_col = if frac > 0.5 {
                        Color32::from_rgb(80, 224, 128)
                    } else if frac > 0.25 {
                        Color32::from_rgb(240, 186, 66)
                    } else {
                        Color32::from_rgb(242, 82, 82)
                    };
                    painter.rect_filled(fill_rect, CornerRadius::same(2), hp_col);
                    painter.text(
                        pos2(sp.x, cursor_y - 9.0),
                        Align2::CENTER_CENTER,
                        format!("{name} {hp:.0}/{max_hp:.0}"),
                        FontId::proportional(9.5),
                        Color32::from_rgb(232, 238, 248),
                    );
                    cursor_y += 10.0;
                }

                // MoveSpeed modifier indicator if modified!
                if let Some(&(base_spd, cur_spd)) = snap.attributes.get("MoveSpeed") {
                    if (cur_spd - base_spd).abs() > 0.05 {
                        painter.text(
                            pos2(sp.x, cursor_y),
                            Align2::CENTER_CENTER,
                            format!("Speed {cur_spd:.1} ({:+.1})", cur_spd - base_spd),
                            FontId::proportional(9.0),
                            Color32::from_rgb(138, 224, 255),
                        );
                        cursor_y += 10.0;
                    }
                }

                // Active debuff/buff GAS tags (compact)
                let state_tags: Vec<&str> = snap
                    .active_tags
                    .iter()
                    .map(|(t_s, _)| t_s.as_str())
                    .filter(|t_s| {
                        t_s.starts_with("State.") || t_s.starts_with("Element.State.")
                    })
                    .take(2)
                    .collect();
                if !state_tags.is_empty() {
                    let joined = state_tags
                        .iter()
                        .map(|s| s.rsplit('.').next().unwrap_or(s))
                        .collect::<Vec<_>>()
                        .join(" · ");
                    painter.text(
                        pos2(sp.x, cursor_y),
                        Align2::CENTER_CENTER,
                        format!("[{joined}]"),
                        FontId::proportional(9.0),
                        Color32::from_rgb(232, 182, 255),
                    );
                }
            }
        }

        // 7. Floating Animated GAS Damage / Heal Delta Numbers
        for pop in &self.popups {
            if let Some(sp) = proj.project(pop.pos) {
                let fade = (1.0 - pop.age / pop.ttl.max(0.05)).clamp(0.0, 1.0);
                let c = Color32::from_rgba_unmultiplied(
                    pop.color.r(),
                    pop.color.g(),
                    pop.color.b(),
                    (fade * 255.0) as u8,
                );
                painter.text(
                    sp,
                    Align2::CENTER_CENTER,
                    &pop.text,
                    FontId::proportional(14.0),
                    c,
                );
            }
        }

        // 8. Corner HUD Telemetry Badges (Subject, Particles, Arcs, SFX/Rumble/Hook Pulses)
        let title = match self.subject {
            PreviewSubject::Reaction(r) => {
                tf(
                    "elem_debug.preview.hud_reaction",
                    &[("name", &reaction_short_label(r))],
                ) /* Reaction Preview: {name} */
            }
            PreviewSubject::Projectile(e) => {
                tf(
                    "elem_debug.preview.hud_projectile",
                    &[("name", &elem_short_label(e))],
                ) /* Projectile Preview: {name} */
            }
        };
        painter.text(
            rect.min + vec2(8.0, 7.0),
            Align2::LEFT_TOP,
            title,
            FontId::proportional(11.0),
            Color32::from_rgb(232, 238, 248),
        );

        let stats_txt = tf(
            "elem_debug.preview.hud_stats",
            &[
                ("t", &format!("{:.1}", self.elapsed_cycle)),
                ("p", &self.vfx.particle_count()),
                ("a", &self.vfx.lightning_bolt_count()),
            ],
        ) /* t={t}s · {p} VFX · {a} Arcs */;
        painter.text(
            pos2(rect.right() - 8.0, rect.top() + 7.0),
            Align2::RIGHT_TOP,
            stats_txt,
            FontId::monospace(10.0),
            Color32::from_rgb(156, 174, 198),
        );

        // Active Pulse Badges (bottom-left: SFX, Camera Shake, Rumble, Luau Hook)
        let mut badge_y = rect.bottom() - 10.0;
        if !self.last_presentation_summary.is_empty() {
            painter.text(
                pos2(rect.left() + 8.0, badge_y),
                Align2::LEFT_BOTTOM,
                &self.last_presentation_summary,
                FontId::monospace(9.5),
                Color32::from_rgb(126, 214, 255),
            );
            badge_y -= 13.0;
        }
        for b in self.pulse_badges.iter().rev().take(3) {
            painter.text(
                pos2(rect.left() + 8.0, badge_y),
                Align2::LEFT_BOTTOM,
                format!("● {}", b.label),
                FontId::monospace(9.5),
                b.color,
            );
            badge_y -= 12.0;
        }

        // Orbit hint (bottom-right)
        painter.text(
            pos2(rect.right() - 8.0, rect.bottom() - 8.0),
            Align2::RIGHT_BOTTOM,
            t("elem_debug.preview.cam_hint") /* LMB Orbit · Scroll Zoom · DblClick Replay */,
            FontId::proportional(9.5),
            Color32::from_rgba_unmultiplied(150, 162, 182, 165),
        );

        // Crisp Viewport Border
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, theme::BORDER_STRONG),
            egui::StrokeKind::Inside,
        );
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
    .default_size(vec2(540.0, 420.0))
    .min_size(vec2(340.0, 260.0))
    .show(ctx, |ui| {
        // Quick Subject Switcher right inside the floating preview window!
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
