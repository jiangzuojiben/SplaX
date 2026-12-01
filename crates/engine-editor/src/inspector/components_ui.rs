use crate::inspector::{ComponentEditOut, ComponentInspector, InspectorUiState};
use engine_ecs::components::{
    ClothPinMode, ClothSheetComp, EntityId, ForceFieldComp, ForceFieldKind, MpmBodyComp,
    MpmMaterialKind, Transform,
};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_splat::scene_script::{ParticleVolume, SolidNode};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::types::{AnimMode, FootprintShape};
use glam::Vec3;

pub fn registered_component_inspectors() -> Vec<Box<dyn ComponentInspector>> {
    vec![
        Box::new(TransformInspector),
        Box::new(SdfSolidInspector),
        Box::new(ParticleEmitterInspector),
        Box::new(MpmBodyInspector),
        Box::new(ClothSheetInspector),
        Box::new(ForceFieldInspector),
    ]
}

// ─────────────────────────── 1. Transform ───────────────────────────

struct TransformInspector;

impl ComponentInspector for TransformInspector {
    fn type_id(&self) -> &'static str {
        "transform"
    }
    fn title(&self) -> &'static str {
        "Transform"
    }
    fn icon(&self) -> &'static str {
        "✥"
    }
    fn removable(&self) -> bool {
        false
    }
    fn is_present(&self, _bp: &EntityBlueprint) -> bool {
        true
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default()
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default()
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let mut tr = bp.transform;
        let mut changed = false;

        ui.horizontal(|ui| {
            ui.label("Pos");
            changed |= drag_vec3(ui, &mut tr.pos, 0.04);
        });
        ui.horizontal(|ui| {
            ui.label("Rot");
            changed |= drag_vec3(ui, &mut tr.rot_deg, 1.0);
        });
        ui.horizontal(|ui| {
            ui.label("Scl");
            changed |= drag_vec3(ui, &mut tr.scale, 0.02);
        });
        ui.horizontal(|ui| {
            if ui.small_button("Reset Transform").clicked() {
                tr = Transform::default();
                changed = true;
            }
            if bp.parent.is_some() {
                if let Some(wp) = world_pos {
                    ui.weak(format!("World: ({:.2}, {:.2}, {:.2})", wp.x, wp.y, wp.z));
                }
            }
        });

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    transform: Some(tr),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("tr:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 2. SDF Solid ───────────────────────────

struct SdfSolidInspector;

impl ComponentInspector for SdfSolidInspector {
    fn type_id(&self) -> &'static str {
        "sdf_solid"
    }
    fn title(&self) -> &'static str {
        "SDF Solid"
    }
    fn icon(&self) -> &'static str {
        "◆"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.solid.is_some()
    }
    fn add_default(&self, bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            solid: Some(Some(SolidNode {
                name: bp.name.clone(),
                shape: SdfShape::Sphere { radius: 0.45 },
                op: CsgOp::Union,
                pos: bp.transform.pos,
                rot_deg: bp.transform.rot_deg,
                scale: bp.transform.scale,
                color: [100, 200, 255],
                ramp_id: 3,
                kind_id: next_kind_id,
                footprint: FootprintShape::HardDisc,
                density: 0.96,
                anisotropy: 0.25,
                splat_scale: 0.88,
                jitter: 0.25,
                color_noise: 0.06,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
            })),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            solid: Some(None),
            ..Default::default()
        }
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut s) = bp.solid.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        // Shape variant selector
        let cur_shape_name = sdf_shape_label(&s.shape);
        let cur_ext = s.shape.local_half_extents();
        let approx_r = cur_ext.x.max(cur_ext.y).max(cur_ext.z).max(0.1);
        egui::ComboBox::from_id_salt(("sdf_shape", id.0))
            .selected_text(cur_shape_name)
            .show_ui(ui, |ui| {
                for name in [
                    "Sphere",
                    "Box",
                    "RoundBox",
                    "Cylinder",
                    "Capsule",
                    "Torus",
                    "Cone",
                    "Ellipsoid",
                ] {
                    if ui
                        .selectable_label(cur_shape_name == name, name)
                        .clicked()
                        && cur_shape_name != name
                    {
                        s.shape = match name {
                            "Sphere" => SdfShape::Sphere { radius: approx_r },
                            "Box" => SdfShape::Box {
                                half_extents: cur_ext.to_array(),
                            },
                            "RoundBox" => SdfShape::RoundBox {
                                half_extents: cur_ext.to_array(),
                                radius: (approx_r * 0.12).clamp(0.01, 0.25),
                            },
                            "Cylinder" => SdfShape::Cylinder {
                                radius: cur_ext.x.max(0.1),
                                half_height: cur_ext.y.max(0.1),
                            },
                            "Capsule" => SdfShape::Capsule {
                                radius: (approx_r * 0.45).max(0.08),
                                half_height: (approx_r * 0.55).max(0.08),
                            },
                            "Torus" => SdfShape::Torus {
                                major_radius: approx_r * 0.75,
                                minor_radius: (approx_r * 0.25).max(0.05),
                            },
                            "Cone" => SdfShape::Cone {
                                radius: cur_ext.x.max(0.1),
                                height: (cur_ext.y * 2.0).max(0.2),
                            },
                            _ => SdfShape::Ellipsoid {
                                radii: cur_ext.to_array(),
                            },
                        };
                        changed = true;
                    }
                }
            });

        // Shape parameters
        match &mut s.shape {
            SdfShape::Sphere { radius } => {
                changed |= ui
                    .add(egui::Slider::new(radius, 0.05..=4.0).text("Radius"))
                    .changed();
            }
            SdfShape::Box { half_extents } => {
                ui.horizontal(|ui| {
                    ui.label("Half Ext");
                    changed |= drag_vec3_clamped(ui, half_extents, 0.02, 0.03..=6.0);
                });
            }
            SdfShape::RoundBox {
                half_extents,
                radius,
            } => {
                ui.horizontal(|ui| {
                    ui.label("Half Ext");
                    changed |= drag_vec3_clamped(ui, half_extents, 0.02, 0.03..=6.0);
                });
                changed |= ui
                    .add(egui::Slider::new(radius, 0.0..=1.0).text("Bevel R"))
                    .changed();
            }
            SdfShape::Cylinder {
                radius,
                half_height,
            }
            | SdfShape::Capsule {
                radius,
                half_height,
            } => {
                changed |= ui
                    .add(egui::Slider::new(radius, 0.04..=4.0).text("Radius"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(half_height, 0.04..=4.0).text("Half H"))
                    .changed();
            }
            SdfShape::Torus {
                major_radius,
                minor_radius,
            } => {
                changed |= ui
                    .add(egui::Slider::new(major_radius, 0.1..=4.0).text("Major R"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(minor_radius, 0.03..=1.5).text("Minor R"))
                    .changed();
            }
            SdfShape::Cone { radius, height } => {
                changed |= ui
                    .add(egui::Slider::new(radius, 0.05..=4.0).text("Radius"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(height, 0.08..=6.0).text("Height"))
                    .changed();
            }
            SdfShape::Ellipsoid { radii } => {
                ui.horizontal(|ui| {
                    ui.label("Radii");
                    changed |= drag_vec3_clamped(ui, radii, 0.02, 0.04..=5.0);
                });
            }
        }

        // CSG Operation
        ui.horizontal(|ui| {
            ui.label("CSG:");
            let op_name = csg_op_label(s.op);
            egui::ComboBox::from_id_salt(("csg_op", id.0))
                .selected_text(op_name)
                .width(125.0)
                .show_ui(ui, |ui| {
                    for name in [
                        "Union",
                        "Subtract",
                        "Intersect",
                        "SmoothUnion",
                        "SmoothSubtract",
                    ] {
                        if ui.selectable_label(op_name == name, name).clicked() && op_name != name {
                            s.op = match name {
                                "Union" => CsgOp::Union,
                                "Subtract" => CsgOp::Subtract,
                                "Intersect" => CsgOp::Intersect,
                                "SmoothUnion" => CsgOp::SmoothUnion { k: 0.18 },
                                _ => CsgOp::SmoothSubtract { k: 0.18 },
                            };
                            changed = true;
                        }
                    }
                });
            match &mut s.op {
                CsgOp::SmoothUnion { k } | CsgOp::SmoothSubtract { k } => {
                    changed |= ui
                        .add(egui::DragValue::new(k).speed(0.01).range(0.01..=2.0).prefix("k="))
                        .changed();
                }
                _ => {}
            }
        });

        ui.separator();

        // Appearance & Pixel-GS Baking Style
        ui.horizontal(|ui| {
            ui.label("Color:");
            changed |= ui.color_edit_button_srgb(&mut s.color).changed();
            ui.label("Ramp:");
            changed |= ui
                .add(egui::DragValue::new(&mut s.ramp_id).range(0..=7))
                .changed();
            ui.label("Kind:");
            changed |= ui
                .add(egui::DragValue::new(&mut s.kind_id).range(0..=65535))
                .changed();
        });

        egui::ComboBox::from_id_salt(("solid_fp", id.0))
            .selected_text(s.footprint.label())
            .show_ui(ui, |ui| {
                for fp in FootprintShape::ALL {
                    changed |= ui
                        .selectable_value(&mut s.footprint, fp, fp.label())
                        .changed();
                }
            });

        changed |= ui
            .add(egui::Slider::new(&mut s.splat_scale, 0.3..=2.0).text("Splat Scale"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.anisotropy, 0.05..=1.0).text("Anisotropy"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.density, 0.05..=1.0).text("Opacity"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.jitter, 0.0..=1.0).text("Jitter"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.color_noise, 0.0..=0.4).text("Color Noise"))
            .changed();

        // Procedural Animation
        ui.collapsing("Procedural Animation", |ui| {
            changed |= draw_anim_controls(ui, ("solid_anim", id.0), &mut s.anim_mode, &mut s.anim_speed, &mut s.anim_range);
        });

        if changed {
            s.pos = bp.transform.pos;
            s.rot_deg = bp.transform.rot_deg;
            s.scale = bp.transform.scale;
            ComponentEditOut {
                patch: Some(EntityPatch {
                    solid: Some(Some(s)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("solid:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 3. Particle Emitter ───────────────────────────

struct ParticleEmitterInspector;

impl ComponentInspector for ParticleEmitterInspector {
    fn type_id(&self) -> &'static str {
        "particle_emitter"
    }
    fn title(&self) -> &'static str {
        "Particle Emitter"
    }
    fn icon(&self) -> &'static str {
        "✦"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.emitter.is_some()
    }
    fn add_default(&self, bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            emitter: Some(Some(ParticleVolume {
                name: bp.name.clone(),
                center: bp.transform.pos,
                half_extents: [0.5, 0.35, 0.5],
                count: 250,
                radius: 0.08,
                color: [44, 232, 245],
                color_alt: Some([0, 153, 219]),
                ramp_id: 3,
                kind_id: next_kind_id,
                footprint: FootprintShape::HardDisc,
                density: 0.95,
                anim_mode: AnimMode::Static,
                anim_speed: 0.0,
                anim_range: 0.0,
                seed: 42,
            })),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            emitter: Some(None),
            ..Default::default()
        }
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut em) = bp.emitter.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        ui.horizontal(|ui| {
            ui.label("Half Ext");
            changed |= drag_vec3_clamped(ui, &mut em.half_extents, 0.02, 0.02..=6.0);
        });

        // Deferred particle count slider — commits & rebakes ONLY on drag release / focus loss!
        let count_draft = ui_state.emitter_count_draft.get_or_insert(em.count);
        let count_resp = ui.add(
            egui::Slider::new(count_draft, 10..=4000)
                .text("Count (release to rebake)"),
        );
        if !count_resp.dragged() && !count_resp.has_focus() {
            if (count_resp.drag_stopped() || count_resp.lost_focus() || count_resp.clicked())
                && *count_draft != em.count
            {
                em.count = *count_draft;
                changed = true;
            } else if *count_draft != em.count && !count_resp.changed() {
                *count_draft = em.count;
            }
        }

        changed |= ui
            .add(egui::Slider::new(&mut em.radius, 0.02..=0.5).text("Radius"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut em.density, 0.05..=1.0).text("Opacity"))
            .changed();

        ui.horizontal(|ui| {
            ui.label("Color:");
            changed |= ui.color_edit_button_srgb(&mut em.color).changed();
            let mut has_alt = em.color_alt.is_some();
            if ui.checkbox(&mut has_alt, "Alt").changed() {
                em.color_alt = if has_alt { Some(em.color) } else { None };
                changed = true;
            }
            if let Some(ref mut alt) = em.color_alt {
                changed |= ui.color_edit_button_srgb(alt).changed();
            }
        });

        ui.horizontal(|ui| {
            ui.label("Ramp:");
            changed |= ui
                .add(egui::DragValue::new(&mut em.ramp_id).range(0..=7))
                .changed();
            ui.label("Kind:");
            changed |= ui
                .add(egui::DragValue::new(&mut em.kind_id).range(0..=65535))
                .changed();
            ui.label("Seed:");
            changed |= ui.add(egui::DragValue::new(&mut em.seed)).changed();
        });

        egui::ComboBox::from_id_salt(("em_fp", id.0))
            .selected_text(em.footprint.label())
            .show_ui(ui, |ui| {
                for fp in FootprintShape::ALL {
                    changed |= ui
                        .selectable_value(&mut em.footprint, fp, fp.label())
                        .changed();
                }
            });

        ui.collapsing("Procedural Animation", |ui| {
            changed |= draw_anim_controls(ui, ("em_anim", id.0), &mut em.anim_mode, &mut em.anim_speed, &mut em.anim_range);
        });

        if changed {
            em.center = bp.transform.pos;
            ComponentEditOut {
                patch: Some(EntityPatch {
                    emitter: Some(Some(em)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("emitter:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 4. MPM Physics Body ───────────────────────────

struct MpmBodyInspector;

impl ComponentInspector for MpmBodyInspector {
    fn type_id(&self) -> &'static str {
        "mpm_body"
    }
    fn title(&self) -> &'static str {
        "MPM Physics Body"
    }
    fn icon(&self) -> &'static str {
        "⚛"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.mpm_body.is_some()
    }
    fn add_default(&self, bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        let mut m = MpmBodyComp::default();
        if bp.cloth.is_some() {
            m.material = MpmMaterialKind::Cloth;
            m.fill_interior = false;
        }
        EntityPatch {
            mpm_body: Some(Some(m)),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            mpm_body: Some(None),
            ..Default::default()
        }
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut mpm) = bp.mpm_body.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        egui::ComboBox::from_id_salt(("mpm_mat", id.0))
            .selected_text(format!("{:?}", mpm.material))
            .show_ui(ui, |ui| {
                for mat in [
                    MpmMaterialKind::Elastic,
                    MpmMaterialKind::Fluid,
                    MpmMaterialKind::Sand,
                    MpmMaterialKind::Snow,
                    MpmMaterialKind::DynamicRigid,
                    MpmMaterialKind::KinematicRigid,
                    MpmMaterialKind::Cloth,
                ] {
                    changed |= ui
                        .selectable_value(&mut mpm.material, mat, format!("{mat:?}"))
                        .changed();
                }
            });

        changed |= ui
            .add(egui::Slider::new(&mut mpm.density, 0.2..=5.0).text("Density"))
            .changed();
        changed |= ui
            .checkbox(&mut mpm.fill_interior, "Volumetric Interior Fill")
            .changed();

        if !matches!(
            mpm.material,
            MpmMaterialKind::KinematicRigid | MpmMaterialKind::Cloth
        ) {
            changed |= ui
                .add(egui::Slider::new(&mut mpm.youngs_modulus, 100.0..=20000.0).text("Young E"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut mpm.poissons_ratio, 0.05..=0.45).text("Poisson ν"))
                .changed();
        }

        match mpm.material {
            MpmMaterialKind::Snow => {
                changed |= ui
                    .add(egui::Slider::new(&mut mpm.yield_compress, 0.005..=0.15).text("Yield Comp"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut mpm.yield_stretch, 0.002..=0.08).text("Yield Stretch"))
                    .changed();
            }
            MpmMaterialKind::Sand => {
                changed |= ui
                    .add(
                        egui::Slider::new(&mut mpm.friction_angle_deg, 10.0..=55.0)
                            .text("Friction °"),
                    )
                    .changed();
            }
            MpmMaterialKind::KinematicRigid => {
                ui.separator();
                ui.label("Kinematic Motion");
                ui.horizontal(|ui| {
                    ui.label("Lin Vel");
                    changed |= drag_vec3(ui, &mut mpm.kinematic_vel, 0.05);
                });
                ui.horizontal(|ui| {
                    ui.label("Osc Amp");
                    changed |= drag_vec3(ui, &mut mpm.kinematic_osc_amp, 0.05);
                });
                changed |= ui
                    .add(egui::Slider::new(&mut mpm.kinematic_osc_freq, 0.0..=10.0).text("Osc Freq"))
                    .changed();
            }
            _ => {}
        }

        if mpm.material != MpmMaterialKind::KinematicRigid {
            ui.horizontal(|ui| {
                ui.label("Init Vel");
                changed |= drag_vec3(ui, &mut mpm.initial_velocity, 0.05);
            });
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    mpm_body: Some(Some(mpm)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("mpm:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 5. Cloth Sheet ───────────────────────────

struct ClothSheetInspector;

impl ComponentInspector for ClothSheetInspector {
    fn type_id(&self) -> &'static str {
        "cloth_sheet"
    }
    fn title(&self) -> &'static str {
        "Cloth Sheet"
    }
    fn icon(&self) -> &'static str {
        "⚑"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.cloth.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            cloth: Some(Some(ClothSheetComp {
                cols: 12,
                rows: 9,
                spacing: 0.11,
                color: [228, 59, 68],
                ramp_id: 7,
                kind_id: next_kind_id,
                footprint: FootprintShape::Square,
                pin_mode: ClothPinMode::LeftEdge,
                stretch_stiffness: 0.88,
                bend_stiffness: 0.25,
                tear_stretch_ratio: 2.4,
            })),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            cloth: Some(None),
            ..Default::default()
        }
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut c) = bp.cloth.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        // Deferred cols/rows sliders — commit & rebake only on release!
        let cols_draft = ui_state.cloth_cols_draft.get_or_insert(c.cols);
        let cols_resp = ui.add(egui::Slider::new(cols_draft, 3..=36).text("Cols (release)"));
        if !cols_resp.dragged() && !cols_resp.has_focus() {
            if (cols_resp.drag_stopped() || cols_resp.lost_focus() || cols_resp.clicked())
                && *cols_draft != c.cols
            {
                c.cols = *cols_draft;
                changed = true;
            } else if *cols_draft != c.cols && !cols_resp.changed() {
                *cols_draft = c.cols;
            }
        }

        let rows_draft = ui_state.cloth_rows_draft.get_or_insert(c.rows);
        let rows_resp = ui.add(egui::Slider::new(rows_draft, 3..=36).text("Rows (release)"));
        if !rows_resp.dragged() && !rows_resp.has_focus() {
            if (rows_resp.drag_stopped() || rows_resp.lost_focus() || rows_resp.clicked())
                && *rows_draft != c.rows
            {
                c.rows = *rows_draft;
                changed = true;
            } else if *rows_draft != c.rows && !rows_resp.changed() {
                *rows_draft = c.rows;
            }
        }

        changed |= ui
            .add(egui::Slider::new(&mut c.spacing, 0.04..=0.35).text("Spacing"))
            .changed();

        egui::ComboBox::from_id_salt(("cloth_pin", id.0))
            .selected_text(format!("{:?}", c.pin_mode))
            .show_ui(ui, |ui| {
                for pm in [
                    ClothPinMode::None,
                    ClothPinMode::TopEdge,
                    ClothPinMode::TopCorners,
                    ClothPinMode::LeftEdge,
                ] {
                    changed |= ui
                        .selectable_value(&mut c.pin_mode, pm, format!("{pm:?}"))
                        .changed();
                }
            });

        changed |= ui
            .add(egui::Slider::new(&mut c.stretch_stiffness, 0.1..=1.0).text("Stretch"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut c.bend_stiffness, 0.0..=0.8).text("Bend"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut c.tear_stretch_ratio, 0.0..=5.0).text("Tear Ratio"))
            .changed();

        ui.horizontal(|ui| {
            ui.label("Color:");
            changed |= ui.color_edit_button_srgb(&mut c.color).changed();
            ui.label("Ramp:");
            changed |= ui
                .add(egui::DragValue::new(&mut c.ramp_id).range(0..=7))
                .changed();
            ui.label("Kind:");
            changed |= ui
                .add(egui::DragValue::new(&mut c.kind_id).range(0..=65535))
                .changed();
        });

        egui::ComboBox::from_id_salt(("cloth_fp", id.0))
            .selected_text(c.footprint.label())
            .show_ui(ui, |ui| {
                for fp in FootprintShape::ALL {
                    changed |= ui
                        .selectable_value(&mut c.footprint, fp, fp.label())
                        .changed();
                }
            });

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    cloth: Some(Some(c)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("cloth:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 6. Force Field ───────────────────────────

struct ForceFieldInspector;

impl ComponentInspector for ForceFieldInspector {
    fn type_id(&self) -> &'static str {
        "force_field"
    }
    fn title(&self) -> &'static str {
        "Force Field"
    }
    fn icon(&self) -> &'static str {
        "〰"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.force_field.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            force_field: Some(Some(ForceFieldComp {
                kind: ForceFieldKind::Wind,
                strength: 9.0,
                radius: 4.0,
                direction: [1.0, 0.1, 0.2],
                enabled: true,
            })),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            force_field: Some(None),
            ..Default::default()
        }
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut ff) = bp.force_field.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        changed |= ui.checkbox(&mut ff.enabled, "Enabled").changed();
        egui::ComboBox::from_id_salt(("ff_kind", id.0))
            .selected_text(format!("{:?}", ff.kind))
            .show_ui(ui, |ui| {
                for k in [
                    ForceFieldKind::Wind,
                    ForceFieldKind::Vortex,
                    ForceFieldKind::RadialExplosion,
                    ForceFieldKind::GravityZone,
                ] {
                    changed |= ui
                        .selectable_value(&mut ff.kind, k, format!("{k:?}"))
                        .changed();
                }
            });
        changed |= ui
            .add(egui::Slider::new(&mut ff.strength, -30.0..=30.0).text("Strength"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut ff.radius, 0.4..=25.0).text("Radius"))
            .changed();
        if matches!(ff.kind, ForceFieldKind::Wind | ForceFieldKind::GravityZone) {
            ui.horizontal(|ui| {
                ui.label("Dir");
                changed |= drag_vec3(ui, &mut ff.direction, 0.05);
            });
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    force_field: Some(Some(ff)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("ff:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── Shared UI Helpers ───────────────────────────

fn drag_vec3(ui: &mut egui::Ui, v: &mut [f32; 3], speed: f32) -> bool {
    let mut c = false;
    c |= ui.add(egui::DragValue::new(&mut v[0]).speed(speed).prefix("X:")).changed();
    c |= ui.add(egui::DragValue::new(&mut v[1]).speed(speed).prefix("Y:")).changed();
    c |= ui.add(egui::DragValue::new(&mut v[2]).speed(speed).prefix("Z:")).changed();
    c
}

fn drag_vec3_clamped(
    ui: &mut egui::Ui,
    v: &mut [f32; 3],
    speed: f32,
    range: std::ops::RangeInclusive<f32>,
) -> bool {
    let mut c = false;
    c |= ui
        .add(
            egui::DragValue::new(&mut v[0])
                .speed(speed)
                .range(range.clone())
                .prefix("X:"),
        )
        .changed();
    c |= ui
        .add(
            egui::DragValue::new(&mut v[1])
                .speed(speed)
                .range(range.clone())
                .prefix("Y:"),
        )
        .changed();
    c |= ui
        .add(
            egui::DragValue::new(&mut v[2])
                .speed(speed)
                .range(range)
                .prefix("Z:"),
        )
        .changed();
    c
}

fn draw_anim_controls(
    ui: &mut egui::Ui,
    id_salt: (&str, u64),
    mode: &mut AnimMode,
    speed: &mut f32,
    range: &mut f32,
) -> bool {
    let mut changed = false;
    egui::ComboBox::from_id_salt(id_salt)
        .selected_text(format!("{mode:?}"))
        .show_ui(ui, |ui| {
            for m in [
                AnimMode::Static,
                AnimMode::WindSway,
                AnimMode::BobFloat,
                AnimMode::WaterFall,
                AnimMode::OrbitSwirl,
                AnimMode::PulseBreath,
            ] {
                changed |= ui
                    .selectable_value(mode, m, format!("{m:?}"))
                    .changed();
            }
        });
    if *mode != AnimMode::Static {
        changed |= ui
            .add(egui::Slider::new(speed, 0.0..=8.0).text("Speed"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(range, 0.0..=2.0).text("Range"))
            .changed();
    }
    changed
}

fn sdf_shape_label(s: &SdfShape) -> &'static str {
    match s {
        SdfShape::Sphere { .. } => "Sphere",
        SdfShape::Box { .. } => "Box",
        SdfShape::RoundBox { .. } => "RoundBox",
        SdfShape::Cylinder { .. } => "Cylinder",
        SdfShape::Capsule { .. } => "Capsule",
        SdfShape::Torus { .. } => "Torus",
        SdfShape::Cone { .. } => "Cone",
        SdfShape::Ellipsoid { .. } => "Ellipsoid",
    }
}

fn csg_op_label(op: CsgOp) -> &'static str {
    match op {
        CsgOp::Union => "Union",
        CsgOp::Subtract => "Subtract",
        CsgOp::Intersect => "Intersect",
        CsgOp::SmoothUnion { .. } => "SmoothUnion",
        CsgOp::SmoothSubtract { .. } => "SmoothSubtract",
    }
}
