use crate::inspector::{ComponentEditOut, ComponentInspector, InspectorUiState};
use engine_command::command::EngineCommand;
use engine_core::camera::ProjectionMode;
use engine_core::render_settings::{AnimMode, FootprintShape, VolumeStylizeMode};
use engine_ecs::components::{
    AbilitySystemComp, CameraComp, ClothPinMode, ClothSheetComp, CsgGroupComp,
    DirectionalLightComp, EntityId, ForceFieldComp, ForceFieldKind, MaterialPaletteMode,
    MpmBodyComp, MpmMaterialKind, ParticleVolumeComp, PixelMaterialComp, PointLightComp,
    ProceduralAnimComp, ProceduralSdfComp, RectLightComp, ScriptComp, ScriptValue, ShadingModel,
    SkyLightComp, SkyLightMode, SplatAssetRefComp, SpotLightComp, Transform, VolumeComp,
    VolumeProceduralShape, VolumeSourceKind,
};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_gas::{AbilityDef, AbilitySpec, GameplayTag};
use engine_scene::scene_doc::{
    camera_transform_and_comp_from_orbit, sun_angles_from_transform, transform_with_sun_angles,
};
use engine_splat::sdf::{CsgOp, SdfShape};
use glam::Vec3;

pub fn registered_component_inspectors() -> Vec<Box<dyn ComponentInspector>> {
    vec![
        Box::new(TransformInspector),
        Box::new(SplatAssetRefInspector),
        Box::new(CsgGroupInspector),
        Box::new(ProceduralSdfInspector),
        Box::new(ParticleVolumeInspector),
        Box::new(ClothSheetInspector),
        Box::new(PixelMaterialInspector),
        Box::new(ProceduralAnimInspector),
        Box::new(MpmBodyInspector),
        Box::new(ForceFieldInspector),
        Box::new(DirectionalLightInspector),
        Box::new(PointLightInspector),
        Box::new(SpotLightInspector),
        Box::new(RectLightInspector),
        Box::new(SkyLightInspector),
        Box::new(CameraInspector),
        Box::new(AbilitySystemInspector),
        Box::new(ScriptInspector),
        Box::new(VolumeInspector),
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

// ─────────────────────────── 2. Splat Asset Ref ───────────────────────────

struct SplatAssetRefInspector;

impl ComponentInspector for SplatAssetRefInspector {
    fn type_id(&self) -> &'static str {
        "splat_asset_ref"
    }
    fn title(&self) -> &'static str {
        "Splat Asset Ref"
    }
    fn icon(&self) -> &'static str {
        "📦"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.splat_asset.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            splat_asset: Some(Some(SplatAssetRefComp::default())),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            splat_asset: Some(None),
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
        let Some(mut sa) = bp.splat_asset.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.label(format!("Asset ID: #{}", sa.asset.0));
        if let Some(ref uri) = sa.source_uri {
            ui.small(format!("URI: {uri}"));
        } else {
            ui.small("No external file attached");
        }
        if ui.button("📂 Browse .ply / .splat / .bin...").clicked() {
            if let Some(p) = rfd::FileDialog::new()
                .add_filter("Splat Assets", &["ply", "splat", "bin"])
                .pick_file()
            {
                sa.asset = engine_core::render_settings::AssetId::INVALID;
                sa.source_uri = Some(p.display().to_string());
                changed = true;
            }
        }
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    splat_asset: Some(Some(sa)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("sa:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 3. CSG Group ───────────────────────────

struct CsgGroupInspector;

impl ComponentInspector for CsgGroupInspector {
    fn type_id(&self) -> &'static str {
        "csg_group"
    }
    fn title(&self) -> &'static str {
        "CSG Sculpt Group"
    }
    fn icon(&self) -> &'static str {
        "🧩"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.csg_group.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            csg_group: Some(Some(CsgGroupComp { resolution: None })),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            csg_group: Some(None),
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
        let Some(mut cg) = bp.csg_group.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.small("Child ProceduralSdf nodes are jointly CSG-evaluated and cached as one group asset.");
        let mut has_res = cg.resolution.is_some();
        if ui.checkbox(&mut has_res, "Custom Resolution Override").changed() {
            cg.resolution = if has_res { Some(0.11) } else { None };
            changed = true;
        }
        if let Some(ref mut r) = cg.resolution {
            changed |= ui
                .add(egui::Slider::new(r, 0.05..=0.28).text("Group Res"))
                .changed();
        }
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    csg_group: Some(Some(cg)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("csg_group:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 4. Procedural SDF (Pure Geometry) ───────────────────────────

struct ProceduralSdfInspector;

impl ComponentInspector for ProceduralSdfInspector {
    fn type_id(&self) -> &'static str {
        "procedural_sdf"
    }
    fn title(&self) -> &'static str {
        "Procedural SDF"
    }
    fn icon(&self) -> &'static str {
        "◆"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.sdf.is_some()
    }
    fn add_default(&self, bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        let mut patch = EntityPatch {
            sdf: Some(Some(ProceduralSdfComp::default())),
            ..Default::default()
        };
        if bp.material.is_none() {
            patch.material = Some(Some(PixelMaterialComp {
                outline_group_id: next_kind_id,
                ..Default::default()
            }));
        }
        patch
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            sdf: Some(None),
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
        let Some(mut s) = bp.sdf.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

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

        changed |= ui
            .add(egui::Slider::new(&mut s.splat_scale, 0.3..=2.0).text("Splat Scale"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.anisotropy, 0.05..=1.0).text("Anisotropy"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.jitter, 0.0..=1.0).text("Jitter"))
            .changed();

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    sdf: Some(Some(s)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("sdf:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 5. Particle Volume ───────────────────────────

struct ParticleVolumeInspector;

impl ComponentInspector for ParticleVolumeInspector {
    fn type_id(&self) -> &'static str {
        "particle_volume"
    }
    fn title(&self) -> &'static str {
        "Particle Volume"
    }
    fn icon(&self) -> &'static str {
        "✦"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.particle_volume.is_some()
    }
    fn add_default(&self, bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        let mut patch = EntityPatch {
            particle_volume: Some(Some(ParticleVolumeComp::default())),
            ..Default::default()
        };
        if bp.material.is_none() {
            patch.material = Some(Some(PixelMaterialComp {
                color: [44, 232, 245],
                color_alt: Some([0, 153, 219]),
                ramp_id: 3,
                outline_group_id: next_kind_id,
                ..Default::default()
            }));
        }
        patch
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            particle_volume: Some(None),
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
        let Some(mut pv) = bp.particle_volume.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        ui.horizontal(|ui| {
            ui.label("Half Ext");
            changed |= drag_vec3_clamped(ui, &mut pv.half_extents, 0.02, 0.02..=6.0);
        });

        // Deferred particle count slider — commits & rebakes ONLY on drag release / focus loss!
        let count_draft = ui_state.emitter_count_draft.get_or_insert(pv.count);
        let count_resp =
            ui.add(egui::Slider::new(count_draft, 10..=4000).text("Count (release to rebake)"));
        if !count_resp.dragged() && !count_resp.has_focus() {
            if (count_resp.drag_stopped() || count_resp.lost_focus() || count_resp.clicked())
                && *count_draft != pv.count
            {
                pv.count = *count_draft;
                changed = true;
            } else if *count_draft != pv.count && !count_resp.changed() {
                *count_draft = pv.count;
            }
        }

        changed |= ui
            .add(egui::Slider::new(&mut pv.radius, 0.02..=0.5).text("Radius"))
            .changed();
        ui.horizontal(|ui| {
            ui.label("Seed:");
            changed |= ui.add(egui::DragValue::new(&mut pv.seed)).changed();
        });

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    particle_volume: Some(Some(pv)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("pv:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 6. Cloth Sheet ───────────────────────────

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
    fn add_default(&self, bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        let mut patch = EntityPatch {
            cloth: Some(Some(ClothSheetComp::default())),
            ..Default::default()
        };
        if bp.material.is_none() {
            patch.material = Some(Some(PixelMaterialComp {
                color: [228, 59, 68],
                ramp_id: 7,
                footprint: FootprintShape::Square,
                outline_group_id: next_kind_id,
                ..Default::default()
            }));
        }
        patch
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

// ─────────────────────────── 7. Pixel Material (Shared Across All Renderables!) ───────────────────────────

struct PixelMaterialInspector;

impl ComponentInspector for PixelMaterialInspector {
    fn type_id(&self) -> &'static str {
        "pixel_material"
    }
    fn title(&self) -> &'static str {
        "PBR / Pixel Material"
    }
    fn icon(&self) -> &'static str {
        "🎨"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.material.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            material: Some(Some(PixelMaterialComp {
                outline_group_id: next_kind_id,
                ..Default::default()
            })),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            material: Some(None),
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
        let Some(mut m) = bp.material.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        // ─── Group 1: UE 5.9 Surface PBR ───────────────────────────
        ui.strong("Surface PBR (Zero-Rebake Live)");
        ui.horizontal(|ui| {
            ui.label("Base Color:");
            changed |= ui.color_edit_button_srgb(&mut m.color).changed();
            let mut has_alt = m.color_alt.is_some();
            if ui.checkbox(&mut has_alt, "Alt").changed() {
                m.color_alt = if has_alt { Some(m.color) } else { None };
                changed = true;
            }
            if let Some(ref mut alt) = m.color_alt {
                changed |= ui.color_edit_button_srgb(alt).changed();
            }
        });
        changed |= ui
            .add(egui::Slider::new(&mut m.metallic, 0.0..=1.0).text("Metallic"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut m.roughness, 0.04..=1.0).text("Roughness"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut m.specular, 0.0..=1.0).text("Specular"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut m.ao, 0.0..=1.0).text("Material AO"))
            .changed();
        ui.horizontal(|ui| {
            ui.label("Emissive:");
            let mut em_rgb = [
                (m.emissive_color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (m.emissive_color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (m.emissive_color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            ];
            if ui.color_edit_button_srgb(&mut em_rgb).changed() {
                m.emissive_color = [
                    em_rgb[0] as f32 / 255.0,
                    em_rgb[1] as f32 / 255.0,
                    em_rgb[2] as f32 / 255.0,
                ];
                changed = true;
            }
            changed |= ui
                .add(
                    egui::DragValue::new(&mut m.emissive_intensity)
                        .speed(0.1)
                        .range(0.0..=50.0)
                        .prefix("Int:"),
                )
                .changed();
        });

        // ─── Group 2: UE 5.9 Shading Model ─────────────────────────
        ui.separator();
        ui.strong("Shading Model");
        egui::ComboBox::from_id_salt(("mat_sm", id.0))
            .selected_text(m.shading_model.label())
            .show_ui(ui, |ui| {
                for sm in ShadingModel::ALL {
                    changed |= ui
                        .selectable_value(&mut m.shading_model, sm, sm.label())
                        .changed();
                }
            });
        match m.shading_model {
            ShadingModel::ClearCoat => {
                changed |= ui
                    .add(egui::Slider::new(&mut m.clear_coat, 0.0..=1.0).text("Clear Coat"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut m.clear_coat_roughness, 0.02..=1.0)
                            .text("Coat Rough"),
                    )
                    .changed();
            }
            ShadingModel::Subsurface
            | ShadingModel::TwoSidedFoliage
            | ShadingModel::Cloth => {
                let lbl = if m.shading_model == ShadingModel::Cloth {
                    "Fuzz Color:"
                } else {
                    "Subsurface:"
                };
                ui.horizontal(|ui| {
                    ui.label(lbl);
                    changed |= ui.color_edit_button_srgb(&mut m.subsurface_color).changed();
                });
                let op_lbl = if m.shading_model == ShadingModel::Cloth {
                    "Cloth Weight"
                } else {
                    "SSS Opacity"
                };
                changed |= ui
                    .add(egui::Slider::new(&mut m.subsurface_opacity, 0.0..=1.0).text(op_lbl))
                    .changed();
            }
            ShadingModel::VolumetricMedia => {
                ui.separator();
                ui.strong("Volumetric Gaussian Media");
                changed |= ui
                    .add(egui::Slider::new(&mut m.vol_density, 0.05..=12.0).text("Density σt"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut m.vol_absorption, 0.0..=4.0).text("Absorption"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut m.vol_phase_g_fwd, -0.5..=0.95).text("HG Fwd g"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut m.vol_phase_g_back, -0.8..=0.4).text("HG Back g"))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut m.vol_phase_lobe_blend, 0.0..=1.0)
                            .text("Lobe Blend"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut m.vol_multi_scatter, 0.0..=2.0)
                            .text("Multi-Scatter"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut m.vol_blackbody_temp_k, 0.0..=6500.0)
                            .text("Blackbody K"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut m.vol_blackbody_intensity, 0.0..=8.0)
                            .text("Blackbody Int"),
                    )
                    .changed();
                ui.horizontal(|ui| {
                    changed |= ui.checkbox(&mut m.vol_cast_shadow, "Cast MBOIT").changed();
                    changed |= ui.checkbox(&mut m.vol_receive_shadows, "Recv Shadows").changed();
                });
                egui::ComboBox::from_id_salt(("mat_vol_stylize", id.0))
                    .selected_text(format!("{:?}", m.vol_stylize_mode))
                    .show_ui(ui, |ui| {
                        for sm in [
                            engine_core::render_settings::VolumeStylizeMode::SceneDefault,
                            engine_core::render_settings::VolumeStylizeMode::Pixelized,
                            engine_core::render_settings::VolumeStylizeMode::SmoothHdr,
                        ] {
                            changed |= ui
                                .selectable_value(&mut m.vol_stylize_mode, sm, format!("{sm:?}"))
                                .changed();
                        }
                    });
            }
            _ => {}
        }

        // ─── Group 3: Pixel Stylization ────────────────────────────
        ui.separator();
        ui.strong("Pixel Stylization");
        egui::ComboBox::from_id_salt(("mat_pal_mode", id.0))
            .selected_text(m.palette_mode.label())
            .show_ui(ui, |ui| {
                for pm in MaterialPaletteMode::ALL {
                    changed |= ui
                        .selectable_value(&mut m.palette_mode, pm, pm.label())
                        .changed();
                }
            });

        ui.horizontal(|ui| {
            ui.label("Ramp:");
            changed |= ui
                .add(egui::DragValue::new(&mut m.ramp_id).range(0..=7))
                .changed();
            ui.label("Outline ID:");
            changed |= ui
                .add(egui::DragValue::new(&mut m.outline_group_id).range(0..=65535))
                .changed();
        });

        egui::ComboBox::from_id_salt(("mat_fp", id.0))
            .selected_text(m.footprint.label())
            .show_ui(ui, |ui| {
                for fp in FootprintShape::ALL {
                    changed |= ui
                        .selectable_value(&mut m.footprint, fp, fp.label())
                        .changed();
                }
            });

        changed |= ui
            .add(egui::Slider::new(&mut m.opacity, 0.05..=1.0).text("Opacity"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut m.color_noise, 0.0..=0.4).text("Color Noise"))
            .changed();

        if bp.splat_asset.is_some() {
            changed |= ui
                .checkbox(&mut m.tint_override, "Override Imported RGB")
                .changed();
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    material: Some(Some(m)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("mat:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 8. Procedural Animation (Shared!) ───────────────────────────

struct ProceduralAnimInspector;

impl ComponentInspector for ProceduralAnimInspector {
    fn type_id(&self) -> &'static str {
        "procedural_anim"
    }
    fn title(&self) -> &'static str {
        "Procedural Anim"
    }
    fn icon(&self) -> &'static str {
        "✨"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.anim.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            anim: Some(Some(ProceduralAnimComp {
                mode: AnimMode::BobFloat,
                speed: 1.8,
                range: 0.14,
            })),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            anim: Some(None),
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
        let Some(mut a) = bp.anim else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        egui::ComboBox::from_id_salt(("proc_anim", id.0))
            .selected_text(format!("{:?}", a.mode))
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
                        .selectable_value(&mut a.mode, m, format!("{m:?}"))
                        .changed();
                }
            });
        if a.mode != AnimMode::Static {
            changed |= ui
                .add(egui::Slider::new(&mut a.speed, 0.0..=8.0).text("Speed"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut a.range, 0.0..=2.0).text("Range"))
                .changed();
        }
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    anim: Some(Some(a)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("anim:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 9. MPM Physics Body ───────────────────────────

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
                    MpmMaterialKind::Smoke,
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

// ─────────────────────────── 10. Force Field ───────────────────────────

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

// ─────────────────────────── 11. Directional Light ───────────────────────────

struct DirectionalLightInspector;

impl ComponentInspector for DirectionalLightInspector {
    fn type_id(&self) -> &'static str {
        "directional_light"
    }
    fn title(&self) -> &'static str {
        "Directional Light"
    }
    fn icon(&self) -> &'static str {
        "☀"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.directional_light.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            directional_light: Some(Some(DirectionalLightComp::default())),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            directional_light: Some(None),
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
        let Some(mut dl) = bp.directional_light.clone() else {
            return ComponentEditOut::default();
        };
        let mut light_changed = false;
        let mut angle_changed = false;

        light_changed |= ui.checkbox(&mut dl.enabled, "Enabled").changed();

        let (mut az_deg, mut el_deg) = sun_angles_from_transform(&bp.transform);
        angle_changed |= ui
            .add(egui::Slider::new(&mut az_deg, -180.0..=180.0).text("Sun Azimuth °"))
            .on_hover_text("Synced 2-way with Transform Y rotation")
            .changed();
        angle_changed |= ui
            .add(egui::Slider::new(&mut el_deg, 5.0..=89.0).text("Sun Elevation °"))
            .on_hover_text("Synced 2-way with Transform X rotation")
            .changed();

        light_changed |= ui
            .add(egui::Slider::new(&mut dl.intensity, 0.0..=1.5).text("Relight Intensity"))
            .changed();
        light_changed |= ui
            .add(egui::Slider::new(&mut dl.ambient, 0.0..=1.0).text("Ambient"))
            .changed();
        ui.horizontal(|ui| {
            ui.label("Tint:");
            let mut rgb = [
                (dl.color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (dl.color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (dl.color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            ];
            if ui.color_edit_button_srgb(&mut rgb).changed() {
                dl.color = [
                    rgb[0] as f32 / 255.0,
                    rgb[1] as f32 / 255.0,
                    rgb[2] as f32 / 255.0,
                ];
                light_changed = true;
            }
        });
        light_changed |= ui.checkbox(&mut dl.cast_shadows, "Cast Shadows (CSM)").changed();
        if dl.cast_shadows {
            light_changed |= ui
                .add(egui::Slider::new(&mut dl.cascade_count, 1..=2).text("Cascades"))
                .changed();
            light_changed |= ui
                .add(egui::Slider::new(&mut dl.shadow_bias, 0.0..=0.02).text("Depth Bias"))
                .changed();
            light_changed |= ui
                .add(egui::Slider::new(&mut dl.normal_bias, 0.0..=0.25).text("Normal Bias"))
                .changed();
            light_changed |= ui
                .add(
                    egui::Slider::new(&mut dl.contact_shadow_length, 0.0..=1.5)
                        .text("Contact Len"),
                )
                .changed();
        }
        let preview_tr = if angle_changed {
            transform_with_sun_angles(&bp.transform, az_deg, el_deg)
        } else {
            bp.transform
        };
        let sun = preview_tr
            .to_mat4()
            .transform_vector3(Vec3::Z)
            .normalize_or_zero();
        ui.small(format!(
            "Sun Dir: ({:.2}, {:.2}, {:.2})",
            sun.x, sun.y, sun.z
        ));

        if light_changed || angle_changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    transform: if angle_changed { Some(preview_tr) } else { None },
                    directional_light: if light_changed { Some(Some(dl)) } else { None },
                    ..Default::default()
                }),
                coalesce_key: Some(if angle_changed && !light_changed {
                    format!("dir_light_angle:{}", id.0)
                } else {
                    format!("dir_light:{}", id.0)
                }),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 11b. Point Light ───────────────────────────

struct PointLightInspector;

impl ComponentInspector for PointLightInspector {
    fn type_id(&self) -> &'static str {
        "point_light"
    }
    fn title(&self) -> &'static str {
        "Point Light"
    }
    fn icon(&self) -> &'static str {
        "💡"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.point_light.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            point_light: Some(Some(PointLightComp::default())),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            point_light: Some(None),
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
        let Some(mut pl) = bp.point_light.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut pl.enabled, "Enabled").changed();
        changed |= edit_rgb_f32(ui, "Color:", &mut pl.color);
        changed |= ui
            .add(egui::Slider::new(&mut pl.intensity, 0.0..=60.0).text("Intensity"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut pl.radius, 0.2..=40.0).text("Atten Radius"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut pl.source_radius, 0.0..=2.0).text("Source Radius"))
            .changed();
        changed |= ui
            .checkbox(&mut pl.use_inverse_squared, "Inverse-Squared Falloff")
            .changed();
        if !pl.use_inverse_squared {
            changed |= ui
                .add(egui::Slider::new(&mut pl.falloff_exponent, 0.5..=8.0).text("Falloff Exp"))
                .changed();
        }
        changed |= ui
            .checkbox(&mut pl.cast_shadows, "Cast Cube Shadows (Atlas)")
            .changed();

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    point_light: Some(Some(pl)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("point_light:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 11c. Spot Light ───────────────────────────

struct SpotLightInspector;

impl ComponentInspector for SpotLightInspector {
    fn type_id(&self) -> &'static str {
        "spot_light"
    }
    fn title(&self) -> &'static str {
        "Spot Light"
    }
    fn icon(&self) -> &'static str {
        "🔦"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.spot_light.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            spot_light: Some(Some(SpotLightComp::default())),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            spot_light: Some(None),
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
        let Some(mut sl) = bp.spot_light.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut sl.enabled, "Enabled").changed();
        changed |= edit_rgb_f32(ui, "Color:", &mut sl.color);
        changed |= ui
            .add(egui::Slider::new(&mut sl.intensity, 0.0..=80.0).text("Intensity"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut sl.radius, 0.5..=50.0).text("Range"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut sl.inner_cone_deg, 1.0..=80.0).text("Inner Cone °"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut sl.outer_cone_deg, 2.0..=88.0).text("Outer Cone °"))
            .changed();
        if sl.inner_cone_deg > sl.outer_cone_deg - 0.5 {
            sl.outer_cone_deg = (sl.inner_cone_deg + 0.5).min(88.0);
        }
        changed |= ui
            .add(egui::Slider::new(&mut sl.source_radius, 0.0..=2.0).text("Source Radius"))
            .changed();
        changed |= ui
            .checkbox(&mut sl.cast_shadows, "Cast Spot Shadow (Atlas)")
            .changed();

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    spot_light: Some(Some(sl)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("spot_light:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 11d. Rect Area Light ───────────────────────────

struct RectLightInspector;

impl ComponentInspector for RectLightInspector {
    fn type_id(&self) -> &'static str {
        "rect_light"
    }
    fn title(&self) -> &'static str {
        "Rect Area Light"
    }
    fn icon(&self) -> &'static str {
        "▭"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.rect_light.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            rect_light: Some(Some(RectLightComp::default())),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            rect_light: Some(None),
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
        let Some(mut rl) = bp.rect_light.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut rl.enabled, "Enabled").changed();
        changed |= edit_rgb_f32(ui, "Color:", &mut rl.color);
        changed |= ui
            .add(egui::Slider::new(&mut rl.intensity, 0.0..=50.0).text("Intensity"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut rl.radius, 0.5..=40.0).text("Range"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut rl.width, 0.1..=10.0).text("Width"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut rl.height, 0.1..=10.0).text("Height"))
            .changed();

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    rect_light: Some(Some(rl)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("rect_light:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 11e. Sky Light (IBL / L2 SH) ───────────────────────────

struct SkyLightInspector;

impl ComponentInspector for SkyLightInspector {
    fn type_id(&self) -> &'static str {
        "sky_light"
    }
    fn title(&self) -> &'static str {
        "Sky Light (L2 SH + IBL)"
    }
    fn icon(&self) -> &'static str {
        "☁"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.sky_light.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            sky_light: Some(Some(SkyLightComp::default())),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            sky_light: Some(None),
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
        let Some(mut sky) = bp.sky_light.clone() else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut sky.enabled, "Enabled").changed();
        egui::ComboBox::from_id_salt(("sky_mode", id.0))
            .selected_text(format!("{:?}", sky.mode))
            .show_ui(ui, |ui| {
                for m in [SkyLightMode::ThreeStopGradient, SkyLightMode::ProceduralAtmosphere] {
                    changed |= ui
                        .selectable_value(&mut sky.mode, m, format!("{m:?}"))
                        .changed();
                }
            });
        changed |= ui
            .add(egui::Slider::new(&mut sky.intensity, 0.0..=3.0).text("Intensity"))
            .changed();
        changed |= edit_rgb_f32(ui, "Zenith:", &mut sky.zenith_color);
        changed |= edit_rgb_f32(ui, "Horizon:", &mut sky.horizon_color);
        changed |= edit_rgb_f32(ui, "Ground:", &mut sky.ground_color);

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    sky_light: Some(Some(sky)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("sky_light:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 12. Camera ───────────────────────────

struct CameraInspector;

impl ComponentInspector for CameraInspector {
    fn type_id(&self) -> &'static str {
        "camera"
    }
    fn title(&self) -> &'static str {
        "Camera"
    }
    fn icon(&self) -> &'static str {
        "📷"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.camera.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            camera: Some(Some(CameraComp::default())),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            camera: Some(None),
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
        let Some(mut cam) = bp.camera.clone() else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut changed = false;
        let mut aligned_transform: Option<Transform> = None;

        ui.add_enabled_ui(!is_playing, |ui| {
            changed |= ui.checkbox(&mut cam.is_primary, "Primary Game Camera").changed();
            ui.horizontal(|ui| {
                ui.label("Projection:");
                changed |= ui
                    .radio_value(&mut cam.projection, ProjectionMode::Orthographic, "Ortho")
                    .changed();
                changed |= ui
                    .radio_value(&mut cam.projection, ProjectionMode::Perspective, "Persp")
                    .changed();
            });
            match cam.projection {
                ProjectionMode::Orthographic => {
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut cam.ortho_half_height, 0.4..=25.0)
                                .text("Ortho Half-H"),
                        )
                        .changed();
                }
                ProjectionMode::Perspective => {
                    changed |= ui
                        .add(egui::Slider::new(&mut cam.fov_y_deg, 18.0..=100.0).text("FOV Y °"))
                        .changed();
                }
            }
            changed |= ui
                .add(egui::Slider::new(&mut cam.focus_distance, 0.5..=60.0).text("Focus Dist"))
                .changed();
            ui.horizontal(|ui| {
                ui.label("Clip:");
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut cam.near)
                            .speed(0.05)
                            .range(0.01..=50.0)
                            .prefix("Near:"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut cam.far)
                            .speed(1.0)
                            .range(2.0..=500.0)
                            .prefix("Far:"),
                    )
                    .changed();
            });
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!is_playing, egui::Button::new("📷 Align to Viewport"))
                .on_hover_text(
                    "Copy the free Editor Viewport camera position, angle, and projection into this Camera entity",
                )
                .clicked()
            {
                let (tr, new_cam) = camera_transform_and_comp_from_orbit(
                    &ui_state.viewport_ctx.editor_camera,
                    &cam,
                    ui_state.viewport_ctx.parent_global,
                    bp.transform.scale,
                );
                aligned_transform = Some(tr);
                cam = new_cam;
                changed = true;
            }

            let is_this_previewed = ui_state.viewport_ctx.preview_game_camera
                && ui_state.viewport_ctx.active_primary_camera_id == Some(id);
            let is_active_primary = ui_state.viewport_ctx.active_in_hierarchy
                && ui_state.viewport_ctx.active_primary_camera_id == Some(id);
            if ui
                .add_enabled(
                    is_active_primary,
                    egui::SelectableLabel::new(is_this_previewed, "👁 Preview"),
                )
                .on_hover_text(if is_active_primary {
                    "Toggle live Viewport preview through this Camera entity"
                } else {
                    "Activate this entity and make it the active Primary Game Camera to preview"
                })
                .clicked()
            {
                ui_state.pending_preview_game_camera = Some(!is_this_previewed);
            }
        });

        if !is_playing && changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    transform: aligned_transform,
                    camera: Some(Some(cam)),
                    ..Default::default()
                }),
                coalesce_key: if aligned_transform.is_some() {
                    None
                } else {
                    Some(format!("cam_comp:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 13. Ability System (Unreal GAS) ───────────────────────────

struct AbilitySystemInspector;

impl ComponentInspector for AbilitySystemInspector {
    fn type_id(&self) -> &'static str {
        "ability_system"
    }
    fn title(&self) -> &'static str {
        "Ability System (GAS)"
    }
    fn icon(&self) -> &'static str {
        "⚡"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.ability_system.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            ability_system: Some(Some(AbilitySystemComp::combat_starter(100.0, 100.0, 20.0))),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            ability_system: Some(None),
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
        let Some(mut asc) = bp.ability_system.clone() else {
            return ComponentEditOut::default();
        };

        // ── Live GAS Debugger (Play Mode) ──
        if ui_state.viewport_ctx.is_playing {
            if let Some(snap) = ui_state.viewport_ctx.gas_snapshot.clone() {
                ui.colored_label(
                    egui::Color32::from_rgb(110, 235, 145),
                    "● Live GAS Debugger (Play Mode)",
                );

                // Health & Mana visual bars
                if let (Some(&(_, hp)), Some(&(_, max_hp))) = (
                    snap.attributes.get("Health"),
                    snap.attributes.get("MaxHealth"),
                ) {
                    let frac = if max_hp > 1e-4 {
                        (hp / max_hp).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let fill = if frac > 0.5 {
                        egui::Color32::from_rgb(70, 205, 110)
                    } else if frac > 0.25 {
                        egui::Color32::from_rgb(235, 180, 60)
                    } else {
                        egui::Color32::from_rgb(235, 75, 75)
                    };
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .fill(fill)
                            .text(format!("HP: {:.1} / {:.1}", hp, max_hp)),
                    );
                }
                if let (Some(&(_, mp)), Some(&(_, max_mp))) = (
                    snap.attributes.get("Mana"),
                    snap.attributes.get("MaxMana"),
                ) {
                    if max_mp > 0.0 {
                        let frac = (mp / max_mp).clamp(0.0, 1.0);
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .fill(egui::Color32::from_rgb(65, 175, 240))
                                .text(format!("MP: {:.1} / {:.1}", mp, max_mp)),
                        );
                    }
                }

                ui.add_space(4.0);
                egui::Grid::new(("gas_live_attrs", id.0))
                    .striped(true)
                    .num_columns(3)
                    .show(ui, |ui| {
                        ui.strong("Attribute");
                        ui.strong("Base");
                        ui.strong("Current");
                        ui.end_row();
                        for (name, &(base, cur)) in &snap.attributes {
                            ui.label(name);
                            ui.label(format!("{base:.1}"));
                            let delta = cur - base;
                            let txt = if delta.abs() > 1e-3 {
                                let col = if delta > 0.0 {
                                    egui::Color32::from_rgb(100, 235, 140)
                                } else {
                                    egui::Color32::from_rgb(245, 110, 110)
                                };
                                egui::RichText::new(format!("{cur:.1} ({delta:+.1})")).color(col)
                            } else {
                                egui::RichText::new(format!("{cur:.1}"))
                            };
                            ui.label(txt);
                            ui.end_row();
                        }
                    });

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.strong("Tags:");
                    if snap.active_tags.is_empty() {
                        ui.weak("(none)");
                    } else {
                        for (t, cnt) in &snap.active_tags {
                            let col = if t.starts_with("State.Debuff") {
                                egui::Color32::from_rgb(245, 110, 110)
                            } else if t.starts_with("Cooldown") {
                                egui::Color32::from_rgb(240, 195, 85)
                            } else if t.starts_with("State.Buff") {
                                egui::Color32::from_rgb(105, 225, 140)
                            } else {
                                egui::Color32::from_rgb(155, 195, 240)
                            };
                            ui.colored_label(col, format!("[{t} ×{cnt}]"));
                        }
                    }
                });
                ui.horizontal(|ui| {
                    let has_stun = snap
                        .active_tags
                        .iter()
                        .any(|(t, _)| t == "State.Debuff.Stun");
                    if ui
                        .small_button("+ Loose Stun")
                        .on_hover_text("Add loose State.Debuff.Stun tag to test ability interruption")
                        .clicked()
                    {
                        ui_state.pending_extra_commands.push((
                            EngineCommand::GasAddTag {
                                entity: id,
                                tag: GameplayTag::new("State.Debuff.Stun"),
                            },
                            None,
                        ));
                    }
                    if has_stun
                        && ui
                            .small_button("- Loose Stun")
                            .on_hover_text("Remove loose State.Debuff.Stun tag (GE-granted stuns expire with their effect)")
                            .clicked()
                    {
                        ui_state.pending_extra_commands.push((
                            EngineCommand::GasRemoveTag {
                                entity: id,
                                tag: GameplayTag::new("State.Debuff.Stun"),
                            },
                            None,
                        ));
                    }
                });

                if !snap.active_effects.is_empty() {
                    ui.add_space(4.0);
                    ui.strong("Active Effects:");
                    for eff in &snap.active_effects {
                        ui.horizontal(|ui| {
                            let label = if eff.infinite {
                                format!("{} (×{}, ∞)", eff.id, eff.stacks)
                            } else {
                                format!(
                                    "{} (×{}, {:.1}s / {:.1}s)",
                                    eff.id, eff.stacks, eff.remaining_duration, eff.total_duration
                                )
                            };
                            ui.label(label);
                            if eff.inhibited {
                                ui.colored_label(
                                    egui::Color32::from_rgb(190, 160, 90),
                                    "[INHIBITED]",
                                );
                            }
                        });
                        if !eff.infinite && eff.total_duration > 1e-4 {
                            let frac = (eff.remaining_duration / eff.total_duration).clamp(0.0, 1.0);
                            ui.add(egui::ProgressBar::new(frac).desired_height(6.0));
                        }
                    }
                }

                if !snap.granted_abilities.is_empty() {
                    ui.add_space(4.0);
                    ui.strong("Granted Abilities:");
                    for ab in &snap.granted_abilities {
                        ui.horizontal(|ui| {
                            if let Some(ref key) = ab.input_key {
                                ui.colored_label(
                                    egui::Color32::from_rgb(130, 210, 255),
                                    format!("[{}]", key.to_ascii_uppercase()),
                                );
                            }
                            ui.label(&ab.id);
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let btn = ui.add_enabled(
                                        ab.can_activate,
                                        egui::Button::new("▶ Activate").small(),
                                    );
                                    let tip = ab
                                        .failure_reason
                                        .as_deref()
                                        .unwrap_or("Activate GameplayAbility now");
                                    if btn.on_hover_text(tip).clicked() {
                                        ui_state.pending_extra_commands.push((
                                            EngineCommand::GasActivateAbility {
                                                entity: id,
                                                ability_id: ab.id.clone(),
                                                target: None,
                                            },
                                            None,
                                        ));
                                    }
                                },
                            );
                        });
                        if ab.cooldown_remaining > 1e-3 && ab.cooldown_total > 1e-4 {
                            let frac = (ab.cooldown_remaining / ab.cooldown_total).clamp(0.0, 1.0);
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .fill(egui::Color32::from_rgb(235, 175, 65))
                                    .desired_height(12.0)
                                    .text(format!("CD {:.1}s", ab.cooldown_remaining)),
                            );
                        }
                    }
                }
                return ComponentEditOut::default();
            }
        }

        // ── Edit Mode Authoring UI ──
        let mut changed = false;
        ui.strong("Initial Attributes:");
        let attr_names: Vec<String> = asc.attributes.attributes.keys().cloned().collect();
        for name in attr_names {
            if let Some(mut base_val) = asc.attributes.get_base(&name) {
                ui.horizontal(|ui| {
                    ui.label(&name);
                    if ui
                        .add(egui::DragValue::new(&mut base_val).speed(1.0))
                        .changed()
                    {
                        asc.attributes.set_base(&name, base_val);
                        changed = true;
                    }
                });
            }
        }
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut ui_state.new_attr_name_draft)
                    .hint_text("Attr name")
                    .desired_width(90.0),
            );
            ui.add(egui::DragValue::new(&mut ui_state.new_attr_val_draft).speed(1.0));
            if ui.small_button("+ Attr").clicked() {
                let k = ui_state.new_attr_name_draft.trim().to_string();
                if !k.is_empty() {
                    asc.attributes.define(k, ui_state.new_attr_val_draft, None);
                    ui_state.new_attr_name_draft.clear();
                    changed = true;
                }
            }
        });

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.strong("Initial Tags:");
            let mut rm_idx = None;
            for (idx, t) in asc.initial_tags.iter().enumerate() {
                if ui.small_button(format!("{} ×", t.0)).clicked() {
                    rm_idx = Some(idx);
                }
            }
            if let Some(i) = rm_idx {
                asc.initial_tags.remove(i);
                changed = true;
            }
            ui.add(
                egui::TextEdit::singleline(&mut ui_state.new_gas_tag_draft)
                    .hint_text("State.Tag")
                    .desired_width(84.0),
            );
            if ui.small_button("+").clicked() {
                let t = ui_state.new_gas_tag_draft.trim().to_string();
                if !t.is_empty() {
                    asc.initial_tags.push(GameplayTag::new(t));
                    ui_state.new_gas_tag_draft.clear();
                    changed = true;
                }
            }
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.strong(format!("Granted Abilities ({}):", asc.granted_abilities.len()));
            if ui.small_button("+ Ability").clicked() {
                let mut idx = asc.granted_abilities.len() + 1;
                while asc
                    .granted_abilities
                    .iter()
                    .any(|s| s.def.id == format!("Ability.Custom_{idx}"))
                {
                    idx += 1;
                }
                asc.granted_abilities.push(AbilitySpec::new(AbilityDef {
                    id: format!("Ability.Custom_{idx}"),
                    script_module: Some("abilities/gravity_slam".into()),
                    input_key: Some(idx.to_string()),
                    ..Default::default()
                }));
                changed = true;
            }
        });
        let mut rm_ab = None;
        for (idx, spec) in asc.granted_abilities.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                changed |= ui.checkbox(&mut spec.enabled, "").changed();
                changed |= ui
                    .add(egui::TextEdit::singleline(&mut spec.def.id).desired_width(120.0))
                    .changed();
                let mut key_buf = spec.def.input_key.clone().unwrap_or_default();
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut key_buf)
                            .hint_text("Key")
                            .desired_width(34.0),
                    )
                    .changed()
                {
                    spec.def.input_key = if key_buf.trim().is_empty() {
                        None
                    } else {
                        Some(key_buf.trim().to_string())
                    };
                    changed = true;
                }
                if ui.small_button("×").clicked() {
                    rm_ab = Some(idx);
                }
            });
            ui.horizontal(|ui| {
                ui.weak("Luau:");
                let mut mod_buf = spec.def.script_module.clone().unwrap_or_default();
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut mod_buf)
                            .hint_text("abilities/module")
                            .desired_width(150.0),
                    )
                    .changed()
                {
                    spec.def.script_module = if mod_buf.trim().is_empty() {
                        None
                    } else {
                        Some(mod_buf.trim().to_string())
                    };
                    changed = true;
                }
            });
        }
        if let Some(i) = rm_ab {
            asc.granted_abilities.remove(i);
            changed = true;
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    ability_system: Some(Some(asc)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("asc:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 14. Luau Script Component ───────────────────────────

struct ScriptInspector;

impl ComponentInspector for ScriptInspector {
    fn type_id(&self) -> &'static str {
        "script"
    }
    fn title(&self) -> &'static str {
        "Luau Script"
    }
    fn icon(&self) -> &'static str {
        "📜"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.script.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            script: Some(Some(ScriptComp {
                script_path: "behaviors/training_dummy".into(),
                enabled: true,
                params: std::collections::BTreeMap::new(),
            })),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            script: Some(None),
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
        let Some(mut sc) = bp.script.clone() else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut changed = false;

        ui.horizontal(|ui| {
            ui.add_enabled_ui(!is_playing, |ui| {
                changed |= ui.checkbox(&mut sc.enabled, "Enabled").changed();
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .small_button("🔄 Hot Reload")
                    .on_hover_text("Reload this Luau script module immediately")
                    .clicked()
                {
                    ui_state.pending_extra_commands.push((
                        EngineCommand::ScriptReload {
                            module: Some(sc.script_path.clone()),
                        },
                        None,
                    ));
                }
            });
        });

        ui.add_enabled_ui(!is_playing, |ui| {
            ui.horizontal(|ui| {
                ui.label("Module:");
                changed |= ui
                    .add(egui::TextEdit::singleline(&mut sc.script_path).desired_width(140.0))
                    .changed();
                if ui
                    .small_button("Browse...")
                    .on_hover_text("Pick a .luau script under scripts/")
                    .clicked()
                {
                    let mut dialog =
                        rfd::FileDialog::new().add_filter("Luau Scripts", &["luau", "lua"]);
                    if std::path::Path::new("scripts").is_dir() {
                        dialog = dialog.set_directory("scripts");
                    }
                    if let Some(p) = dialog.pick_file() {
                        let norm = p.to_string_lossy().replace('\\', "/");
                        let lower = norm.to_ascii_lowercase();
                        let rel = lower
                            .find("/scripts/")
                            .map(|idx| &norm[idx + "/scripts/".len()..])
                            .unwrap_or(&norm);
                        let trimmed = rel
                            .strip_suffix(".luau")
                            .or_else(|| rel.strip_suffix(".lua"))
                            .unwrap_or(rel);
                        sc.script_path = trimmed.to_string();
                        changed = true;
                    }
                }
            });

            ui.add_space(4.0);
            ui.strong("Exposed Params:");
            let param_keys: Vec<String> = sc.params.keys().cloned().collect();
            let mut rm_param: Option<String> = None;
            for k in param_keys {
                if let Some(val) = sc.params.get_mut(&k) {
                    ui.horizontal(|ui| {
                        ui.label(&k);
                        match val {
                            ScriptValue::Bool(b) => {
                                changed |= ui.checkbox(b, "").changed();
                            }
                            ScriptValue::Number(n) => {
                                changed |= ui.add(egui::DragValue::new(n).speed(0.1)).changed();
                            }
                            ScriptValue::String(s) => {
                                changed |= ui
                                    .add(egui::TextEdit::singleline(s).desired_width(100.0))
                                    .changed();
                            }
                            ScriptValue::Vec3(v) => {
                                changed |= drag_vec3(ui, v, 0.05);
                            }
                        }
                        if ui.small_button("×").clicked() {
                            rm_param = Some(k.clone());
                        }
                    });
                }
            }
            if let Some(rm_k) = rm_param {
                sc.params.remove(&rm_k);
                changed = true;
            }
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut ui_state.new_param_name_draft)
                        .hint_text("param")
                        .desired_width(68.0),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut ui_state.new_param_val_draft)
                        .hint_text("val")
                        .desired_width(64.0),
                );
                if ui.small_button("+ Param").clicked() {
                    let k = ui_state.new_param_name_draft.trim().to_string();
                    let raw = ui_state.new_param_val_draft.trim().to_string();
                    if !k.is_empty() {
                        let parsed = if raw.eq_ignore_ascii_case("true") {
                            ScriptValue::Bool(true)
                        } else if raw.eq_ignore_ascii_case("false") {
                            ScriptValue::Bool(false)
                        } else if let Ok(num) = raw.parse::<f64>() {
                            ScriptValue::Number(num)
                        } else {
                            ScriptValue::String(raw)
                        };
                        sc.params.insert(k, parsed);
                        ui_state.new_param_name_draft.clear();
                        ui_state.new_param_val_draft.clear();
                        changed = true;
                    }
                }
            });
        });

        if !is_playing && changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    script: Some(Some(sc)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("script:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 19. Smolder Volume ───────────────────────────

struct VolumeInspector;

impl ComponentInspector for VolumeInspector {
    fn type_id(&self) -> &'static str {
        "volume"
    }
    fn title(&self) -> &'static str {
        "Smolder Volume"
    }
    fn icon(&self) -> &'static str {
        "💨"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.volume.is_some()
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch {
            volume: Some(Some(VolumeComp::smoke_preset())),
            ..Default::default()
        }
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch {
            volume: Some(None),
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
        let Some(mut vc) = bp.volume.clone() else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut changed = false;

        ui.add_enabled_ui(!is_playing, |ui| {
            changed |= ui.checkbox(&mut vc.enabled, "Enabled").changed();
            ui.horizontal(|ui| {
                ui.label("Preset:");
                if ui.small_button("Smoke").clicked() {
                    vc = VolumeComp::smoke_preset();
                    changed = true;
                }
                if ui.small_button("Fire").clicked() {
                    vc = VolumeComp::fire_preset();
                    changed = true;
                }
                if ui.small_button("Cloud").clicked() {
                    vc = VolumeComp::cloud_preset();
                    changed = true;
                }
                if ui.small_button("Fluid Sim").clicked() {
                    vc = VolumeComp::fluid_sim_preset();
                    changed = true;
                }
            });

            let src_label = match &vc.source {
                VolumeSourceKind::Procedural { .. } => "Procedural SDF/FBM",
                VolumeSourceKind::SparseAsset { .. } => "Sparse .cvol Asset",
                VolumeSourceKind::FluidSim { .. } => "GPU 3D Fluid Sim",
                VolumeSourceKind::MpmInject { .. } => "MLS-MPM Particle Inject",
            };
            egui::ComboBox::from_id_salt(("vol_src", id.0))
                .selected_text(src_label)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(matches!(vc.source, VolumeSourceKind::Procedural { .. }), "Procedural SDF/FBM")
                        .clicked()
                    {
                        vc.source = VolumeSourceKind::Procedural {
                            shape: VolumeProceduralShape::Sphere,
                            fbm_octaves: 3,
                            fbm_scale: 3.5,
                            scroll_vel: [0.0, -0.35, 0.0],
                            edge_softness: 0.25,
                        };
                        changed = true;
                    }
                    if ui
                        .selectable_label(matches!(vc.source, VolumeSourceKind::SparseAsset { .. }), "Sparse .cvol Asset")
                        .clicked()
                    {
                        vc.source = VolumeComp::smoke_preset().source;
                        changed = true;
                    }
                    if ui
                        .selectable_label(matches!(vc.source, VolumeSourceKind::FluidSim { .. }), "GPU 3D Fluid Sim")
                        .clicked()
                    {
                        vc.source = VolumeComp::fluid_sim_preset().source;
                        changed = true;
                    }
                    if ui
                        .selectable_label(matches!(vc.source, VolumeSourceKind::MpmInject { .. }), "MLS-MPM Particle Inject")
                        .clicked()
                    {
                        vc.source = VolumeSourceKind::MpmInject {
                            source_tag: String::new(),
                            splat_radius: 0.28,
                            inject_density: 1.2,
                        };
                        changed = true;
                    }
                });

            match &mut vc.source {
                VolumeSourceKind::Procedural {
                    shape,
                    fbm_octaves,
                    fbm_scale,
                    scroll_vel,
                    edge_softness,
                } => {
                    egui::ComboBox::from_id_salt(("vol_proc_shape", id.0))
                        .selected_text(format!("{shape:?}"))
                        .show_ui(ui, |ui| {
                            for sh in VolumeProceduralShape::ALL {
                                changed |= ui
                                    .selectable_value(shape, sh, sh.label())
                                    .changed();
                            }
                        });
                    changed |= ui.add(egui::Slider::new(fbm_octaves, 0..=4).text("FBM Octaves")).changed();
                    changed |= ui.add(egui::Slider::new(fbm_scale, 0.5..=12.0).text("FBM Scale")).changed();
                    changed |= ui.add(egui::Slider::new(edge_softness, 0.04..=0.5).text("Edge Softness")).changed();
                    ui.horizontal(|ui| {
                        ui.label("Scroll:");
                        changed |= drag_vec3(ui, scroll_vel, 0.05);
                    });
                }
                VolumeSourceKind::SparseAsset {
                    uri,
                    preset,
                    bake_res,
                    frame_rate,
                    looping,
                    ..
                } => {
                    ui.horizontal(|ui| {
                        ui.label(".cvol URI:");
                        changed |= ui
                            .add(egui::TextEdit::singleline(uri).hint_text("(procedural preset)").desired_width(130.0))
                            .changed();
                    });
                    egui::ComboBox::from_id_salt(("vol_preset", id.0))
                        .selected_text(format!("{preset:?}"))
                        .show_ui(ui, |ui| {
                            for pk in [
                                engine_volume::VolumePresetKind::SmokePlume,
                                engine_volume::VolumePresetKind::CumulusCloud,
                                engine_volume::VolumePresetKind::ExplosionFireball,
                                engine_volume::VolumePresetKind::ToxicMist,
                            ] {
                                changed |= ui.selectable_value(preset, pk, format!("{pk:?}")).changed();
                            }
                        });
                    changed |= ui.add(egui::Slider::new(bake_res, 16..=64).text("Bake Res")).changed();
                    changed |= ui.add(egui::Slider::new(frame_rate, 1.0..=30.0).text("FPS")).changed();
                    changed |= ui.checkbox(looping, "Loop Animation").changed();
                }
                VolumeSourceKind::FluidSim {
                    buoyancy,
                    vorticity,
                    dissipation,
                    fuel_rate,
                    emitter_radius,
                    ..
                } => {
                    changed |= ui.add(egui::Slider::new(buoyancy, 0.0..=8.0).text("Buoyancy")).changed();
                    changed |= ui.add(egui::Slider::new(vorticity, 0.0..=6.0).text("Vorticity")).changed();
                    changed |= ui.add(egui::Slider::new(dissipation, 0.85..=0.999).text("Dissipation")).changed();
                    changed |= ui.add(egui::Slider::new(fuel_rate, 0.0..=2.5).text("Fuel Rate")).changed();
                    changed |= ui.add(egui::Slider::new(emitter_radius, 0.08..=0.45).text("Emitter Radius")).changed();
                }
                VolumeSourceKind::MpmInject {
                    splat_radius,
                    inject_density,
                    ..
                } => {
                    changed |= ui.add(egui::Slider::new(splat_radius, 0.08..=0.8).text("Splat Radius")).changed();
                    changed |= ui.add(egui::Slider::new(inject_density, 0.1..=4.0).text("Inject Density")).changed();
                }
            }

            ui.separator();
            changed |= edit_rgb_f32(ui, "Albedo", &mut vc.albedo);
            changed |= ui.add(egui::Slider::new(&mut vc.density_scale, 0.0..=10.0).text("Density")).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.absorption_scale, 0.1..=4.0).text("Absorption")).changed();
            changed |= edit_rgb_f32(ui, "Emissive", &mut vc.emissive_color);
            changed |= ui.add(egui::Slider::new(&mut vc.emissive_intensity, 0.0..=10.0).text("Emissive Int.")).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.blackbody_temp_k, 0.0..=6500.0).text("Blackbody K")).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.blackbody_intensity, 0.0..=10.0).text("Blackbody Int.")).changed();

            ui.separator();
            changed |= ui.add(egui::Slider::new(&mut vc.phase_g_forward, -0.85..=0.85).text("Phase g Fwd")).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.phase_g_back, -0.85..=0.85).text("Phase g Back")).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.phase_lobe_blend, 0.0..=1.0).text("Lobe Blend")).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.multi_scatter_strength, 0.0..=1.0).text("Multi-Scatter")).changed();

            ui.separator();
            changed |= ui.checkbox(&mut vc.cast_volumetric_shadow, "Cast Volumetric Shadow").changed();
            changed |= ui.checkbox(&mut vc.receive_shadows, "Receive Shadows").changed();
            egui::ComboBox::from_id_salt(("vol_stylize", id.0))
                .selected_text(vc.stylize_mode.label())
                .show_ui(ui, |ui| {
                    for sm in VolumeStylizeMode::ALL {
                        changed |= ui.selectable_value(&mut vc.stylize_mode, sm, sm.label()).changed();
                    }
                });
        });

        if !is_playing && changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    volume: Some(Some(vc)),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("volume:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── Shared UI Helpers ───────────────────────────

fn edit_rgb_f32(ui: &mut egui::Ui, label: &str, col: &mut [f32; 3]) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(label);
        let mut rgb = [
            (col[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (col[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (col[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        ];
        if ui.color_edit_button_srgb(&mut rgb).changed() {
            *col = [
                rgb[0] as f32 / 255.0,
                rgb[1] as f32 / 255.0,
                rgb[2] as f32 / 255.0,
            ];
            changed = true;
        }
    });
    changed
}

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
