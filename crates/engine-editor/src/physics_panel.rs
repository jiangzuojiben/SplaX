//! Dockable Studio Physics Workbench (`EditorTab::PhysicsWorkbench`):
//! Havok-style real-time physics solver controls, microsecond profiler telemetry,
//! live Wind / Flowing-Water / Blast / RigidBody sandbox spawner, 8×8 Collision Matrix,
//! 1-click entity physics preset attacher, and 3D Physics Debug Gizmos!

use crate::gizmos::Projector;
use crate::i18n::{UiLanguage, current_language, t, tf};
use crate::theme;
use egui::{Color32, FontId, Pos2, Rect, RichText, Slider, Stroke, Vec2};
use engine_core::camera::OrbitCamera;
use engine_ecs::components::EntityId;
use engine_physics::{PhysicsLayer, PhysicsShape, PhysicsWorldConfig, RigidBodyMode};
use engine_runtime::host::EngineHost;
use glam::{Mat4, Quat, Vec3};

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum PhysicsPanelSubTab {
    #[default]
    Solver,
    Sandbox,
    Matrix,
    Debug,
}

/// Persistent Studio UI state for `EditorTab::PhysicsWorkbench`.
#[derive(Clone, Debug)]
pub struct PhysicsPanelState {
    pub sub_tab: PhysicsPanelSubTab,
    pub show_overlay: bool,
    pub show_colliders: bool,
    pub show_contacts: bool,
    pub show_velocities: bool,
    pub show_joints_strands: bool,
    pub show_water_flow: bool,
    pub show_wind_vectors: bool,
    pub blast_radius: f32,
    pub blast_strength: f32,
    pub wind_dir: [f32; 3],
    pub wind_speed: f32,
    pub wind_gust: f32,
}

impl Default for PhysicsPanelState {
    fn default() -> Self {
        Self {
            sub_tab: PhysicsPanelSubTab::Solver,
            show_overlay: false,
            show_colliders: true,
            show_contacts: true,
            show_velocities: true,
            show_joints_strands: true,
            show_water_flow: true,
            show_wind_vectors: false,
            blast_radius: 6.5,
            blast_strength: 14.0,
            wind_dir: [1.0, 0.0, 0.25],
            wind_speed: 4.5,
            wind_gust: 2.2,
        }
    }
}

/// Deferred actions emitted by `draw_physics_panel` and dispatched by `EditorShell`.
#[derive(Clone, Debug, Default)]
pub struct PhysicsPanelActions {
    pub apply_config: Option<PhysicsWorldConfig>,
    pub single_step: bool,
    pub wake_all: bool,
    pub spawn_rigid: Option<String>,
    pub trigger_blast: Option<(f32, f32)>,
    pub pour_water: bool,
    pub spawn_embers: bool,
    pub set_wind: Option<([f32; 3], f32, f32)>,
    pub attach_preset: Option<(EntityId, String)>,
    pub start_play: bool,
}

/// Draw the dockable `物理工作台` (`Physics Workbench`) panel.
pub fn draw_physics_panel(
    ui: &mut egui::Ui,
    host: &EngineHost,
    state: &mut PhysicsPanelState,
    selected_entity: Option<EntityId>,
    actions: &mut PhysicsPanelActions,
) {
    let is_playing = host.mode.is_playing();
    let stats = &host.physics.stats;
    let mut cfg = host.physics.config.clone();
    let mut cfg_changed = false;

    // ── Header Control Bar ──
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(6.0, 4.0);
        cfg_changed |= ui
            .checkbox(&mut cfg.enabled, t("phys.enabled") /* Physics Enabled */)
            .changed();
        if is_playing {
            let pause_lbl = if cfg.paused {
                t("phys.resume") /* Resume */
            } else {
                t("phys.pause") /* Pause */
            };
            if ui.small_button(pause_lbl).clicked() {
                cfg.paused = !cfg.paused;
                cfg_changed = true;
            }
            if cfg.paused
                && ui
                    .small_button(t("phys.step_once") /* Step 1 Tick */)
                    .clicked()
            {
                actions.single_step = true;
            }
            if ui
                .small_button(t("phys.wake_all") /* Wake All */)
                .clicked()
            {
                actions.wake_all = true;
            }
        } else if ui
            .button(
                RichText::new(t("char_3c.enter_play") /* Play Test */)
                    .color(theme::PLAY_GREEN)
                    .strong(),
            )
            .clicked()
        {
            actions.start_play = true;
        }
        ui.checkbox(
            &mut state.show_overlay,
            t("phys.overlay_toggle") /* 3D Gizmos */,
        );
    });

    // ── Live Profiler & Island Summary Strip ──
    let us_str = stats.last_step_us.to_string();
    let act_str = stats.active_bodies.to_string();
    let slp_str = stats.sleeping_bodies.to_string();
    let cnt_str = stats.contact_points.to_string();
    let isl_str = stats.island_count.to_string();
    ui.label(
        RichText::new(tf(
            "phys.live_banner",
            &[
                ("us", &us_str),
                ("act", &act_str),
                ("slp", &slp_str),
                ("cnt", &cnt_str),
                ("isl", &isl_str),
            ],
        ) /* Step: {us} µs | Active: {act} · Sleep: {slp} | Contacts: {cnt} | Islands: {isl} */)
        .size(10.5)
        .monospace()
        .color(if stats.last_step_us > 2000 {
            theme::PAUSE_AMBER
        } else {
            theme::PLAY_GREEN
        }),
    );

    let jnt_str = stats.joint_count.to_string();
    let str_str = stats.soft_strands.to_string();
    let prt_str = stats.active_particles.to_string();
    let wat_str = stats.wet_water_cells.to_string();
    ui.label(
        RichText::new(tf(
            "phys.live_banner_domains",
            &[
                ("jnt", &jnt_str),
                ("str", &str_str),
                ("prt", &prt_str),
                ("wat", &wat_str),
            ],
        ) /* Joints: {jnt} | Strands: {str} | Sparks: {prt} | Wet Water Cells: {wat} */)
        .size(10.5)
        .monospace()
        .color(theme::TEXT_SECONDARY),
    );

    ui.separator();

    // ── Sub-Tabs ──
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(
            &mut state.sub_tab,
            PhysicsPanelSubTab::Solver,
            t("phys.tab.solver") /* Solver */,
        );
        ui.selectable_value(
            &mut state.sub_tab,
            PhysicsPanelSubTab::Sandbox,
            t("phys.tab.sandbox") /* Forces & Sandbox */,
        );
        ui.selectable_value(
            &mut state.sub_tab,
            PhysicsPanelSubTab::Matrix,
            t("phys.tab.matrix") /* Collision Matrix */,
        );
        ui.selectable_value(
            &mut state.sub_tab,
            PhysicsPanelSubTab::Debug,
            t("phys.tab.debug") /* Debug Gizmos */,
        );
    });
    ui.separator();

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| match state.sub_tab {
            PhysicsPanelSubTab::Solver => {
                draw_solver_tab(ui, &mut cfg, &mut cfg_changed);
            }
            PhysicsPanelSubTab::Sandbox => {
                draw_sandbox_tab(ui, state, selected_entity, is_playing, actions);
            }
            PhysicsPanelSubTab::Matrix => {
                draw_matrix_tab(ui, &mut cfg, &mut cfg_changed);
            }
            PhysicsPanelSubTab::Debug => {
                draw_debug_tab(ui, state);
            }
        });

    if cfg_changed {
        actions.apply_config = Some(cfg);
    }
}

fn draw_solver_tab(ui: &mut egui::Ui, cfg: &mut PhysicsWorldConfig, changed: &mut bool) {
    ui.label(
        RichText::new(t("phys.solver.heading") /* RigidBody PGS/XPBD Solver & Sleeping */)
            .strong()
            .color(theme::ACCENT_BLUE),
    );
    ui.horizontal_wrapped(|ui| {
        if ui.small_button(t("phys.grav.game") /* Crisp Game (-18.5) */).clicked() {
            cfg.gravity = [0.0, -18.5, 0.0];
            *changed = true;
        }
        if ui.small_button(t("phys.grav.earth") /* Earth (-9.81) */).clicked() {
            cfg.gravity = [0.0, -9.81, 0.0];
            *changed = true;
        }
        if ui.small_button(t("phys.grav.moon") /* Low-G (-3.2) */).clicked() {
            cfg.gravity = [0.0, -3.2, 0.0];
            *changed = true;
        }
        if ui.small_button(t("phys.grav.zero") /* Zero-G */).clicked() {
            cfg.gravity = [0.0, 0.0, 0.0];
            *changed = true;
        }
    });
    ui.add_space(4.0);

    egui::Grid::new("phys_solver_grid")
        .num_columns(2)
        .spacing([8.0, 5.0])
        .show(ui, |ui| {
            ui.label(t("phys.gravity") /* Gravity (m/s²) */);
            ui.horizontal(|ui| {
                *changed |= ui
                    .add(egui::DragValue::new(&mut cfg.gravity[0]).speed(0.2).prefix("X:"))
                    .changed();
                *changed |= ui
                    .add(egui::DragValue::new(&mut cfg.gravity[1]).speed(0.2).prefix("Y:"))
                    .changed();
                *changed |= ui
                    .add(egui::DragValue::new(&mut cfg.gravity[2]).speed(0.2).prefix("Z:"))
                    .changed();
            });
            ui.end_row();

            let mut sub_i = cfg.substeps as i32;
            ui.label(t("phys.substeps") /* Fixed Substeps */);
            if ui.add(Slider::new(&mut sub_i, 1..=8)).changed() {
                cfg.substeps = sub_i.clamp(1, 8) as u32;
                *changed = true;
            }
            ui.end_row();

            let mut it_i = cfg.solver_iterations as i32;
            ui.label(t("phys.iterations") /* PGS Iterations */);
            if ui.add(Slider::new(&mut it_i, 2..=20)).changed() {
                cfg.solver_iterations = it_i.clamp(2, 20) as u32;
                *changed = true;
            }
            ui.end_row();

            ui.label(t("phys.sleep_lin") /* Sleep Linear Thresh */);
            *changed |= ui
                .add(Slider::new(&mut cfg.sleep_linear_threshold, 0.01..=0.5).suffix(" m/s"))
                .changed();
            ui.end_row();

            ui.label(t("phys.sleep_delay") /* Island Sleep Delay */);
            *changed |= ui
                .add(Slider::new(&mut cfg.sleep_delay_sec, 0.1..=2.5).suffix(" s"))
                .changed();
            ui.end_row();

            ui.label(t("phys.wind_scale") /* 3D Wind Coupling */);
            *changed |= ui
                .add(Slider::new(&mut cfg.wind_coupling_scale, 0.0..=3.5).suffix("x"))
                .changed();
            ui.end_row();

            ui.label(t("phys.water_flow_en") /* 2.5D Flowing Water */);
            *changed |= ui.checkbox(&mut cfg.water_flow_enabled, "").changed();
            ui.end_row();

            let mut max_p = cfg.max_particles as i32;
            ui.label(t("phys.max_particles") /* Max Sparks / Drops */);
            if ui.add(Slider::new(&mut max_p, 64..=1024)).changed() {
                cfg.max_particles = max_p.clamp(64, 1024) as usize;
                *changed = true;
            }
            ui.end_row();
        });
}

fn draw_sandbox_tab(
    ui: &mut egui::Ui,
    state: &mut PhysicsPanelState,
    selected_entity: Option<EntityId>,
    is_playing: bool,
    actions: &mut PhysicsPanelActions,
) {
    // ── Live Play-Mode Sandbox Tools ──
    ui.label(
        RichText::new(t("phys.sandbox.spawn_heading") /* Live Play-Mode Physics Sandbox */)
            .strong()
            .color(theme::ACCENT_BLUE),
    );
    ui.add_enabled_ui(is_playing, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui.button(t("phys.sandbox.drop_crate") /* Drop Wood Crate */).clicked() {
                actions.spawn_rigid = Some("crate".into());
            }
            if ui.button(t("phys.sandbox.drop_rock") /* Drop Heavy Rock */).clicked() {
                actions.spawn_rigid = Some("rock".into());
            }
            if ui.button(t("phys.sandbox.drop_ball") /* Drop Bouncy Ball */).clicked() {
                actions.spawn_rigid = Some("ball".into());
            }
            if ui.button(t("phys.sandbox.drop_ice") /* Drop Ice Block */).clicked() {
                actions.spawn_rigid = Some("ice".into());
            }
        });
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui
                .button(
                    RichText::new(t("phys.sandbox.blast") /* Radial Blast */)
                        .color(Color32::from_rgb(255, 168, 86))
                        .strong(),
                )
                .clicked()
            {
                actions.trigger_blast = Some((state.blast_radius, state.blast_strength));
            }
            if ui
                .button(
                    RichText::new(t("phys.sandbox.pour_water") /* Pour Flowing Water */)
                        .color(Color32::from_rgb(92, 206, 255))
                        .strong(),
                )
                .clicked()
            {
                actions.pour_water = true;
            }
            if ui
                .button(t("phys.sandbox.spawn_embers") /* Spawn Embers */)
                .clicked()
            {
                actions.spawn_embers = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(t("phys.sandbox.blast_strength") /* Blast Power */);
            ui.add(Slider::new(&mut state.blast_strength, 4.0..=32.0));
        });
    });

    ui.add_space(8.0);
    ui.separator();

    // ── Live Ambient 3D Wind Field Controls ──
    ui.label(
        RichText::new(t("phys.wind.heading") /* Ambient 3D Wind Field */)
            .strong()
            .color(theme::ACCENT_BLUE),
    );
    let mut wind_dirty = false;
    ui.horizontal_wrapped(|ui| {
        if ui.small_button(t("phys.wind.calm") /* Gentle Breeze */).clicked() {
            state.wind_dir = [1.0, 0.0, 0.25];
            state.wind_speed = 3.2;
            state.wind_gust = 1.4;
            wind_dirty = true;
        }
        if ui.small_button(t("phys.wind.strong") /* Strong Gust */).clicked() {
            state.wind_dir = [0.9, 0.05, 0.4];
            state.wind_speed = 9.5;
            state.wind_gust = 4.8;
            wind_dirty = true;
        }
        if ui.small_button(t("phys.wind.reverse") /* Reverse Wind */).clicked() {
            state.wind_dir = [-state.wind_dir[0], state.wind_dir[1], -state.wind_dir[2]];
            wind_dirty = true;
        }
        if ui.small_button(t("phys.wind.still") /* Still Air */).clicked() {
            state.wind_speed = 0.0;
            state.wind_gust = 0.0;
            wind_dirty = true;
        }
    });
    egui::Grid::new("phys_wind_grid")
        .num_columns(2)
        .spacing([8.0, 4.0])
        .show(ui, |ui| {
            ui.label(t("phys.wind.dir") /* Wind Direction */);
            ui.horizontal(|ui| {
                wind_dirty |= ui
                    .add(egui::DragValue::new(&mut state.wind_dir[0]).speed(0.05).prefix("X:"))
                    .changed();
                wind_dirty |= ui
                    .add(egui::DragValue::new(&mut state.wind_dir[1]).speed(0.05).prefix("Y:"))
                    .changed();
                wind_dirty |= ui
                    .add(egui::DragValue::new(&mut state.wind_dir[2]).speed(0.05).prefix("Z:"))
                    .changed();
            });
            ui.end_row();

            ui.label(t("phys.wind.speed") /* Wind Speed */);
            wind_dirty |= ui
                .add(Slider::new(&mut state.wind_speed, 0.0..=22.0).suffix(" m/s"))
                .changed();
            ui.end_row();

            ui.label(t("phys.wind.gust") /* Gust Strength */);
            wind_dirty |= ui
                .add(Slider::new(&mut state.wind_gust, 0.0..=14.0).suffix(" m/s"))
                .changed();
            ui.end_row();
        });
    if wind_dirty {
        actions.set_wind = Some((state.wind_dir, state.wind_speed, state.wind_gust));
    }

    ui.add_space(8.0);
    ui.separator();

    // ── 1-Click Attach Physics Preset to Selected Entity ──
    ui.label(
        RichText::new(t("phys.attach.heading") /* Quick Attach Physics to Selected Entity */)
            .strong()
            .color(theme::ACCENT_BLUE),
    );
    if let Some(eid) = selected_entity {
        ui.horizontal_wrapped(|ui| {
            for (preset, label) in [
                ("wood_crate", t("phys.attach.crate") /* Wood Crate */),
                ("heavy_rock", t("phys.attach.rock") /* Heavy Rock */),
                ("bouncy_ball", t("phys.attach.ball") /* Bouncy Ball */),
                ("ice_block", t("phys.attach.ice") /* Ice Block */),
                ("wind_bell", t("phys.attach.wind_bell") /* Wind Bell Pendulum */),
                ("silk_ribbon", t("phys.attach.silk_ribbon") /* Wind Ribbon */),
                ("flexible_grass", t("phys.attach.flex_grass") /* Flexible Grass */),
                ("water_spring", t("phys.attach.water_spring") /* Water Flow Spring */),
            ] {
                if ui.small_button(label).clicked() {
                    actions.attach_preset = Some((eid, preset.into()));
                }
            }
        });
    } else {
        ui.label(
            RichText::new(t("phys.attach.none") /* Select an entity in Outliner/Viewport to attach a physics preset. */)
                .size(10.5)
                .color(theme::TEXT_MUTED),
        );
    }
}

fn draw_matrix_tab(ui: &mut egui::Ui, cfg: &mut PhysicsWorldConfig, changed: &mut bool) {
    let is_zh = current_language() == UiLanguage::ZhCn;
    ui.label(
        RichText::new(t("phys.matrix.heading") /* 8×8 Collision Layer Matrix */)
            .strong()
            .color(theme::ACCENT_BLUE),
    );
    ui.add_space(4.0);
    egui::Grid::new("phys_collision_matrix_grid")
        .spacing([4.0, 4.0])
        .show(ui, |ui| {
            ui.label("");
            for layer in PhysicsLayer::ALL {
                let lbl = if is_zh { layer.label_zh() } else { layer.label_en() };
                ui.label(RichText::new(lbl).size(10.0).strong());
            }
            ui.end_row();
            for row in PhysicsLayer::ALL {
                let r_lbl = if is_zh { row.label_zh() } else { row.label_en() };
                ui.label(RichText::new(r_lbl).size(10.0).strong());
                for col in PhysicsLayer::ALL {
                    let ri = row.index();
                    let ci = col.index();
                    if ci < ri {
                        ui.label(RichText::new("·").color(theme::TEXT_MUTED));
                    } else {
                        let mut enabled = (cfg.collision_matrix[ri] & col.bit()) != 0;
                        if ui.checkbox(&mut enabled, "").changed() {
                            cfg.toggle_layer_pair(ri, ci);
                            *changed = true;
                        }
                    }
                }
                ui.end_row();
            }
        });
}

fn draw_debug_tab(ui: &mut egui::Ui, state: &mut PhysicsPanelState) {
    ui.label(
        RichText::new(t("phys.debug.heading") /* 3D Physics Gizmo Layers */)
            .strong()
            .color(theme::ACCENT_BLUE),
    );
    ui.checkbox(&mut state.show_overlay, t("phys.debug.master") /* Enable Physics 3D Overlay */);
    ui.separator();
    ui.add_enabled_ui(state.show_overlay, |ui| {
        ui.checkbox(&mut state.show_colliders, t("phys.debug.colliders") /* RigidBody Wireframes (Green=Active / Blue=Sleep) */);
        ui.checkbox(&mut state.show_contacts, t("phys.debug.contacts") /* Contact Points & Normals */);
        ui.checkbox(&mut state.show_velocities, t("phys.debug.velocities") /* Linear Velocity Arrows */);
        ui.checkbox(&mut state.show_joints_strands, t("phys.debug.joints_strands") /* Mechanical Joints & Soft Strands */);
        ui.checkbox(&mut state.show_water_flow, t("phys.debug.water_flow") /* 2.5D Flowing Water Depth & Velocity Arrows */);
        ui.checkbox(&mut state.show_wind_vectors, t("phys.debug.wind_vectors") /* 3D Ambient Wind Field Vectors */);
    });
}

/// Render Havok-style 3D Physics Debug Gizmos directly over Viewport or RunTime!
#[allow(clippy::too_many_arguments)]
pub fn draw_physics_debug_overlay(
    ui: &mut egui::Ui,
    display_rect: Rect,
    host: &EngineHost,
    camera: &OrbitCamera,
    state: &PhysicsPanelState,
    force_all: bool,
) {
    if !display_rect.is_positive() {
        return;
    }
    if !force_all && !state.show_overlay {
        return;
    }

    let virt_size = host.renderer.virtual_size();
    let painter = ui.painter_at(display_rect);
    let proj = Projector::new(camera, display_rect, virt_size.0.max(1), virt_size.1.max(1));
    let snap = host.physics_debug_snapshot();

    let show_col = force_all || state.show_colliders;
    let show_cnt = force_all || state.show_contacts;
    let show_vel = force_all || state.show_velocities;
    let show_jnt = force_all || state.show_joints_strands;
    let show_wat = force_all || state.show_water_flow;
    let show_wnd = force_all || state.show_wind_vectors;

    // 1. RigidBody Colliders (Green = Active Dynamic, Slate-Blue = Sleeping, Orange = Kinematic, Faint Grey = Static)
    if show_col {
        for b in &snap.bodies {
            let pos = Vec3::from_array(b.pos);
            let rot = Quat::from_xyzw(b.rot[0], b.rot[1], b.rot[2], b.rot[3]).normalize();
            let scale = Vec3::from_array(b.scale).abs().max(Vec3::splat(0.05));
            let col = match b.mode {
                RigidBodyMode::Dynamic => {
                    if b.sleeping {
                        Color32::from_rgba_unmultiplied(110, 168, 232, 160)
                    } else {
                        Color32::from_rgb(82, 242, 146)
                    }
                }
                RigidBodyMode::Kinematic => Color32::from_rgb(255, 178, 72),
                RigidBodyMode::Static => Color32::from_rgba_unmultiplied(140, 152, 168, 52),
            };
            let width = if b.mode == RigidBodyMode::Static { 0.8 } else { 1.5 };

            match b.shape {
                PhysicsShape::Sphere { radius } => {
                    let r = radius * scale.max_element();
                    draw_ring(&painter, &proj, pos, Vec3::X, Vec3::Z, r, 16, col, width);
                    draw_ring(&painter, &proj, pos, Vec3::X, Vec3::Y, r, 16, col, width);
                }
                PhysicsShape::Box { half_extents } => {
                    let he = Vec3::new(
                        half_extents[0] * scale.x,
                        half_extents[1] * scale.y,
                        half_extents[2] * scale.z,
                    );
                    if b.mode == RigidBodyMode::Static && he.x.max(he.z) > 15.0 {
                        continue; // Keep huge arena floor wireframe uncluttered
                    }
                    let mat = Mat4::from_rotation_translation(rot, pos);
                    draw_obb(&painter, &proj, mat, he, col, width);
                }
                PhysicsShape::Capsule { radius, half_height }
                | PhysicsShape::Cylinder { radius, half_height } => {
                    let r = radius * scale.x.max(scale.z);
                    let hh = half_height * scale.y;
                    let up = rot * Vec3::Y;
                    let right = rot * Vec3::X;
                    let fwd = rot * Vec3::Z;
                    draw_ring(&painter, &proj, pos + up * hh, right, fwd, r, 14, col, width);
                    draw_ring(&painter, &proj, pos - up * hh, right, fwd, r, 14, col, width);
                }
                PhysicsShape::Auto => {
                    let mat = Mat4::from_rotation_translation(rot, pos);
                    draw_obb(&painter, &proj, mat, scale * 0.45, col, width);
                }
            }

            if show_vel && b.mode == RigidBodyMode::Dynamic && !b.sleeping {
                let vel = Vec3::from_array(b.linear_vel);
                if vel.length() > 0.25 {
                    if let (Some(p0), Some(p1)) = (proj.project(pos), proj.project(pos + vel * 0.25)) {
                        let vcol = Color32::from_rgb(76, 226, 255);
                        painter.line_segment([p0, p1], Stroke::new(1.8_f32, vcol));
                        painter.circle_filled(p1, 2.5, vcol);
                    }
                }
            }
        }
    }

    // 2. Contact Points & Normals
    if show_cnt {
        let ccol = Color32::from_rgb(255, 78, 88);
        for c in &snap.contacts {
            let p = Vec3::from_array(c.pos);
            let n = Vec3::from_array(c.normal);
            if let Some(p0) = proj.project(p) {
                painter.circle_filled(p0, 3.0, ccol);
                if let Some(p1) = proj.project(p + n * 0.35) {
                    painter.line_segment([p0, p1], Stroke::new(1.6_f32, ccol));
                }
            }
        }
    }

    // 3. Mechanical Joints & Soft Strands
    if show_jnt {
        for j in &snap.joints {
            let col = if j.broken {
                Color32::from_rgb(255, 68, 68)
            } else {
                Color32::from_rgb(255, 224, 92)
            };
            if let (Some(p0), Some(p1)) = (
                proj.project(Vec3::from_array(j.anchor_a)),
                proj.project(Vec3::from_array(j.anchor_b)),
            ) {
                painter.line_segment([p0, p1], Stroke::new(2.0_f32, col));
                painter.circle_filled(p1, 3.5, col);
            }
        }
        let scol = Color32::from_rgb(104, 255, 214);
        for st in &snap.strands {
            for pair in st.nodes.windows(2) {
                if let (Some(p0), Some(p1)) = (
                    proj.project(Vec3::from_array(pair[0])),
                    proj.project(Vec3::from_array(pair[1])),
                ) {
                    painter.line_segment([p0, p1], Stroke::new(1.8_f32, scol));
                }
            }
        }
    }

    // 4. 2.5D Flowing Water Depth & Flow Velocity Arrows
    if show_wat {
        let wcol = Color32::from_rgb(64, 198, 255);
        for cell in &snap.flow_cells {
            let p = Vec3::from_array(cell.pos);
            let v = Vec3::new(cell.vel_xz[0], 0.0, cell.vel_xz[1]);
            if let Some(p0) = proj.project(p) {
                painter.circle_filled(p0, (cell.depth * 14.0).clamp(2.0, 5.5), wcol);
                if v.length() > 0.12 {
                    if let Some(p1) = proj.project(p + v.clamp_length_max(2.5) * 0.35) {
                        painter.line_segment([p0, p1], Stroke::new(1.4_f32, Color32::WHITE));
                    }
                }
            }
        }
    }

    // 5. Ambient 3D Wind Field Vector Grid around camera focus
    if show_wnd && host.wind_state.config.enabled {
        let focus = camera.target;
        let wcol = Color32::from_rgba_unmultiplied(186, 246, 255, 165);
        for gx in -2..=2 {
            for gz in -2..=2 {
                let p = Vec3::new(focus.x + gx as f32 * 2.5, (focus.y + 1.2).max(1.2), focus.z + gz as f32 * 2.5);
                let s = host.wind_state.sample_world(p);
                let v = Vec3::from_array(s.velocity);
                if v.length() > 0.2 {
                    if let (Some(p0), Some(p1)) = (proj.project(p), proj.project(p + v.clamp_length_max(6.0) * 0.22)) {
                        painter.line_segment([p0, p1], Stroke::new(1.3_f32, wcol));
                        painter.circle_filled(p1, 2.2, wcol);
                    }
                }
            }
        }
    }

    // Compact live badge when overlay is active
    let st = &host.physics.stats;
    let badge = format!(
        "PHYS: {}us | Act:{} Slp:{} | Cnt:{} | Sparks:{} | Flow:{}",
        st.last_step_us,
        st.active_bodies,
        st.sleeping_bodies,
        st.contact_points,
        st.active_particles,
        st.wet_water_cells
    );
    let galley = painter.layout_no_wrap(
        badge,
        FontId::monospace(10.5),
        Color32::from_rgb(168, 244, 206),
    );
    let pad = Vec2::new(7.0, 3.5);
    let size = galley.size() + pad * 2.0;
    let rect = Rect::from_min_size(
        Pos2::new(display_rect.min.x + 10.0, display_rect.min.y + 10.0),
        size,
    );
    painter.rect_filled(rect, 4.0, Color32::from_rgba_unmultiplied(12, 18, 26, 195));
    painter.galley(rect.min + pad, galley, Color32::WHITE);
}

#[allow(clippy::too_many_arguments)]
fn draw_ring(
    painter: &egui::Painter,
    proj: &Projector,
    center: Vec3,
    ax_u: Vec3,
    ax_v: Vec3,
    radius: f32,
    segs: usize,
    col: Color32,
    width: f32,
) {
    let mut prev: Option<Pos2> = None;
    for i in 0..=segs {
        let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let pt = center + (ax_u * ang.cos() + ax_v * ang.sin()) * radius;
        let cur = proj.project(pt);
        if let (Some(a), Some(b)) = (prev, cur) {
            painter.line_segment([a, b], Stroke::new(width, col));
        }
        prev = cur;
    }
}

fn draw_obb(
    painter: &egui::Painter,
    proj: &Projector,
    mat: Mat4,
    he: Vec3,
    col: Color32,
    width: f32,
) {
    let corners: [Vec3; 8] = [
        Vec3::new(-he.x, -he.y, -he.z),
        Vec3::new(he.x, -he.y, -he.z),
        Vec3::new(he.x, -he.y, he.z),
        Vec3::new(-he.x, -he.y, he.z),
        Vec3::new(-he.x, he.y, -he.z),
        Vec3::new(he.x, he.y, -he.z),
        Vec3::new(he.x, he.y, he.z),
        Vec3::new(-he.x, he.y, he.z),
    ]
    .map(|c| mat.transform_point3(c));
    let edges: [(usize, usize); 12] = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    for (a, b) in edges {
        if let (Some(p0), Some(p1)) = (proj.project(corners[a]), proj.project(corners[b])) {
            painter.line_segment([p0, p1], Stroke::new(width, col));
        }
    }
}
