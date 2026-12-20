//! Interactive Studio Viewport Splat Material Brush, Projection Decal & Eyedropper tool.
//!
//! Strictly Edit-mode gated:
//! - Dragging in `Brush` mode streams lightweight `(EntityId, PaintDab, PaintStrokeStyle)` preview
//!   updates to `EngineHost::preview_paint_dab_gpu` at 60 FPS (zero CPU SDF re-bake), then commits
//!   ONE coalesced undoable `EngineCommand::SplatPaintStroke` on mouse release!
//! - Clicking in `Decal` mode projects a built-in 16×16 stamp or external PNG orthogonally onto
//!   any SDF, CSG, SpriteExtrude, Terrain, DestructibleVoxel, or external Splat asset.
//! - Clicking in `Eyedropper` mode samples the nearest splat's RGB, PBR slot, footprint, and ramp.

use crate::i18n::{footprint_shape_label, t, tf};
use engine_command::command::EngineCommand;
use engine_core::camera::OrbitCamera;
use engine_render_config::render_settings::FootprintShape;
use engine_ecs::components::{EntityId, GlobalTransform};
use engine_runtime::host::EngineHost;
use engine_splat::paint::{
    BuiltInStamp, MAX_PAINT_DABS_PER_STROKE, PaintBlendMode, PaintDab, PaintFalloff, PaintOp,
    PaintStrokeStyle, SplatPaintLayerComp,
};
use glam::{Mat4, Vec3, Vec4};

pub const PAINT_RADIUS_MIN: f32 = 0.04;
pub const PAINT_RADIUS_MAX: f32 = 3.0;
pub const PAINT_RADIUS_DEFAULT: f32 = 0.28;

pub const DECAL_SIZE_MIN: f32 = 0.08;
pub const DECAL_SIZE_MAX: f32 = 2.5;
pub const DECAL_SIZE_DEFAULT: f32 = 0.36;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum SplatPaintSubTool {
    #[default]
    Brush,
    FlowBrush,
    SculptInflate,
    SculptErase,
    Decal,
    Eyedropper,
}

impl SplatPaintSubTool {
    pub fn label(self) -> &'static str {
        match self {
            SplatPaintSubTool::Brush => t("paint.brush") /* 🖌 Brush */,
            SplatPaintSubTool::FlowBrush => t("paint.flow_s_brush") /* 〰 Flow (S.brush) */,
            SplatPaintSubTool::SculptInflate => t("paint.inflate") /* 🫧 Inflate */,
            SplatPaintSubTool::SculptErase => t("paint.erase") /* ✂ Erase */,
            SplatPaintSubTool::Decal => t("paint.decal") /* 🔖 Decal */,
            SplatPaintSubTool::Eyedropper => t("paint.eyedropper") /* 💧 Eyedropper */,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SplatPaintToolState {
    pub sub_tool: SplatPaintSubTool,
    pub color: [u8; 3],
    pub radius: f32,
    pub opacity: f32,
    pub hardness: f32,
    pub blend: PaintBlendMode,
    pub falloff: PaintFalloff,
    pub material_slot: Option<u8>,
    pub footprint: Option<FootprintShape>,
    pub ramp_id: Option<u8>,
    pub normal_cone_cos: f32,
    // Projection decal parameters
    pub decal_stamp: BuiltInStamp,
    pub decal_uri: Option<String>,
    pub decal_size: f32,
    pub decal_depth: f32,
    pub decal_pixel_nearest: bool,
    // Active drag stroke accumulator (committed once on release)
    pub stroke_entity: Option<EntityId>,
    pub stroke_dabs: Vec<PaintDab>,
    pub last_local_pos: Option<Vec3>,
}

impl Default for SplatPaintToolState {
    fn default() -> Self {
        Self {
            sub_tool: SplatPaintSubTool::Brush,
            color: [248, 200, 72],
            radius: PAINT_RADIUS_DEFAULT,
            opacity: 1.0,
            hardness: 0.72,
            blend: PaintBlendMode::Replace,
            falloff: PaintFalloff::Soft,
            material_slot: Some(2), // Brushed Gold starter preset
            footprint: None,
            ramp_id: None,
            normal_cone_cos: 0.15,
            decal_stamp: BuiltInStamp::Star,
            decal_uri: None,
            decal_size: DECAL_SIZE_DEFAULT,
            decal_depth: 0.40,
            decal_pixel_nearest: true,
            stroke_entity: None,
            stroke_dabs: Vec::new(),
            last_local_pos: None,
        }
    }
}

#[inline]
fn clamp_finite(v: f32, lo: f32, hi: f32, default: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        default.clamp(lo, hi)
    }
}

impl SplatPaintToolState {
    pub fn sanitize(&mut self) {
        self.radius = clamp_finite(self.radius, PAINT_RADIUS_MIN, PAINT_RADIUS_MAX, PAINT_RADIUS_DEFAULT);
        self.opacity = clamp_finite(self.opacity, 0.05, 1.0, 1.0);
        self.hardness = clamp_finite(self.hardness, 0.0, 1.0, 0.72);
        self.normal_cone_cos = clamp_finite(self.normal_cone_cos, -1.0, 0.95, 0.15);
        self.decal_size = clamp_finite(self.decal_size, DECAL_SIZE_MIN, DECAL_SIZE_MAX, DECAL_SIZE_DEFAULT);
        self.decal_depth = clamp_finite(self.decal_depth, DECAL_SIZE_MIN, DECAL_SIZE_MAX, 0.40);
    }

    pub fn build_style(&self) -> PaintStrokeStyle {
        PaintStrokeStyle {
            color: self.color,
            opacity: clamp_finite(self.opacity, 0.05, 1.0, 1.0),
            hardness: clamp_finite(self.hardness, 0.0, 1.0, 0.72),
            blend: self.blend,
            falloff: self.falloff,
            ramp_id: self.ramp_id,
            footprint: self.footprint,
            material_slot: self.material_slot,
            normal_cone_cos: clamp_finite(self.normal_cone_cos, -1.0, 0.95, 0.15),
        }
    }

    pub fn is_dragging(&self) -> bool {
        self.stroke_entity.is_some()
    }

    pub fn end_stroke(&mut self) {
        self.stroke_entity = None;
        self.stroke_dabs.clear();
        self.last_local_pos = None;
    }
}

#[derive(Default)]
pub struct SplatPaintInteractionOut {
    pub consumed_drag: bool,
    pub consumed_click: bool,
    pub cancelled_preview: bool,
    pub sampled_status: Option<String>,
}

fn paint_slot_label(slot: Option<u8>) -> &'static str {
    match slot {
        None => t("paint.keep_slot") /* Keep Slot */,
        Some(0) => t("paint.n_0_base_mat") /* 0: Base Mat */,
        Some(1) => t("paint.n_1_matte_paint") /* 1: Matte Paint */,
        Some(2) => t("paint.n_2_brushed_gold") /* 2: Brushed Gold */,
        Some(3) => t("paint.n_3_emissive_rune") /* 3: Emissive Rune */,
        Some(4) => t("paint.n_4_frosted_crystal") /* 4: Frosted Crystal */,
        Some(5) => t("paint.n_5_velvet_moss") /* 5: Velvet Moss */,
        Some(_) => t("paint.custom_slot") /* Custom Slot */,
    }
}

fn paint_preset_name_label(name: &str) -> &str {
    match name {
        "Matte Paint" => t("paint.matte_paint") /* Matte Paint */,
        "Brushed Gold" => t("paint.brushed_gold") /* Brushed Gold */,
        "Emissive Rune" => t("paint.emissive_rune") /* Emissive Rune */,
        "Frosted Crystal" => t("paint.frosted_crystal") /* Frosted Crystal */,
        "Velvet Moss" => t("paint.velvet_moss") /* Velvet Moss */,
        other => other,
    }
}

fn blend_label(b: PaintBlendMode) -> &'static str {
    match b {
        PaintBlendMode::Mix => t("paint.mix") /* Mix */,
        PaintBlendMode::Replace => t("paint.replace") /* Replace */,
        PaintBlendMode::Multiply => t("paint.multiply") /* Multiply */,
        PaintBlendMode::Add => t("paint.add") /* Add */,
        PaintBlendMode::Erase => t("paint.erase_2") /* Erase */,
    }
}

fn falloff_label(f: PaintFalloff) -> &'static str {
    match f {
        PaintFalloff::Soft => t("paint.soft") /* Soft */,
        PaintFalloff::Hard => t("paint.hard") /* Hard */,
        PaintFalloff::PixelDither => t("paint.pixel_dither") /* Pixel Dither */,
    }
}

fn builtin_stamp_label(stamp: BuiltInStamp) -> &'static str {
    match stamp {
        BuiltInStamp::Star => t("paint.star") /* Star */,
        BuiltInStamp::Rune => t("paint.rune") /* Rune */,
        BuiltInStamp::Skull => t("paint.skull") /* Skull */,
        BuiltInStamp::Heart => t("paint.heart") /* Heart */,
        BuiltInStamp::Crack => t("paint.crack") /* Crack */,
        BuiltInStamp::Moss => t("paint.moss") /* Moss */,
        BuiltInStamp::Target => t("paint.target") /* Target */,
        BuiltInStamp::Stripe => t("paint.stripe") /* Stripe */,
    }
}

/// Compact Studio Viewport toolbar for `ViewportToolTab::SplatPaint`.
/// Returns `true` if switching sub-tool aborted an active brush drag (caller should cancel GPU preview).
pub fn draw_splat_paint_toolbar(
    ui: &mut egui::Ui,
    tool: &mut SplatPaintToolState,
    is_playing: bool,
    selected_entity: Option<EntityId>,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> bool {
    let mut cancelled_preview = false;
    tool.sanitize();
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.strong(t("paint.splat_paint") /* 🎨 Splat Paint: */);

        if is_playing {
            ui.colored_label(
                egui::Color32::from_rgb(245, 195, 75),
                t("paint.edit_mode_only_click_stop") /* Edit-mode only — click Stop to paint splats. */,
            );
            return;
        }

        for st in [
            SplatPaintSubTool::Brush,
            SplatPaintSubTool::FlowBrush,
            SplatPaintSubTool::SculptInflate,
            SplatPaintSubTool::SculptErase,
            SplatPaintSubTool::Decal,
            SplatPaintSubTool::Eyedropper,
        ] {
            if ui
                .selectable_label(tool.sub_tool == st, st.label())
                .clicked()
            {
                if tool.sub_tool != st && tool.is_dragging() {
                    cancelled_preview = true;
                }
                tool.sub_tool = st;
                tool.end_stroke();
            }
        }

        ui.separator();
        ui.color_edit_button_srgb(&mut tool.color);

        // PBR Material Slot selector (reuses INSTANCE_FLAG_PER_SPLAT_MAT!)
        egui::ComboBox::from_id_salt("splat_paint_mat_slot")
            .selected_text(paint_slot_label(tool.material_slot))
            .width(126.0)
            .show_ui(ui, |ui| {
                let default_pal = SplatPaintLayerComp::default().palette;
                let choices: [Option<u8>; 7] =
                    [None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)];
                for c in choices {
                    let text = match c {
                        None => t("paint.keep_slot") /* Keep Slot */.to_string(),
                        Some(0) => t("paint.n_0_base_mat") /* 0: Base Mat */.to_string(),
                        Some(k) => default_pal
                            .get((k - 1) as usize)
                            .map(|p| format!("{k}: {}", paint_preset_name_label(&p.name)))
                            .unwrap_or_else(|| {
                                tf("paint.slot_k", &[("k", &k)]) /* Slot {k} */
                            }),
                    };
                    if ui.selectable_label(tool.material_slot == c, text).clicked() {
                        tool.material_slot = c;
                    }
                }
            });

        match tool.sub_tool {
            SplatPaintSubTool::Brush | SplatPaintSubTool::FlowBrush => {
                ui.label(t("paint.r") /* R */);
                ui.add(
                    egui::Slider::new(&mut tool.radius, PAINT_RADIUS_MIN..=PAINT_RADIUS_MAX)
                        .max_decimals(2)
                        .clamping(egui::SliderClamping::Always),
                );
                ui.label(t("paint.op") /* Op */);
                ui.add(
                    egui::Slider::new(&mut tool.opacity, 0.05..=1.0)
                        .max_decimals(2)
                        .clamping(egui::SliderClamping::Always),
                );
                egui::ComboBox::from_id_salt("splat_paint_blend")
                    .selected_text(blend_label(tool.blend))
                    .width(84.0)
                    .show_ui(ui, |ui| {
                        for b in [
                            PaintBlendMode::Replace,
                            PaintBlendMode::Mix,
                            PaintBlendMode::Multiply,
                            PaintBlendMode::Add,
                            PaintBlendMode::Erase,
                        ] {
                            ui.selectable_value(&mut tool.blend, b, blend_label(b));
                        }
                    });
                egui::ComboBox::from_id_salt("splat_paint_falloff")
                    .selected_text(falloff_label(tool.falloff))
                    .width(92.0)
                    .show_ui(ui, |ui| {
                        for f in [
                            PaintFalloff::Soft,
                            PaintFalloff::Hard,
                            PaintFalloff::PixelDither,
                        ] {
                            ui.selectable_value(&mut tool.falloff, f, falloff_label(f));
                        }
                    });
                ui.weak(t("paint.lmb_drag_paint_esc_cancel") /* (LMB drag paint, Esc cancel, RMB pan) */);
            }
            SplatPaintSubTool::SculptInflate | SplatPaintSubTool::SculptErase => {
                ui.add(
                    egui::Slider::new(&mut tool.radius, PAINT_RADIUS_MIN..=PAINT_RADIUS_MAX)
                        .text(t("common.radius") /* Radius */),
                );
                ui.add(
                    egui::Slider::new(&mut tool.opacity, 0.05..=1.0)
                        .text(t("common.strength") /* Strength */),
                );
                ui.weak(t("paint.lmb_drag_non_destructively_sculpt") /* (LMB drag to non-destructively sculpt / erase splats) */);
            }
            SplatPaintSubTool::Decal => {
                egui::ComboBox::from_id_salt("splat_paint_stamp")
                    .selected_text(if tool.decal_uri.is_some() {
                        t("paint.custom_png") /* Custom PNG */
                    } else {
                        builtin_stamp_label(tool.decal_stamp)
                    })
                    .width(105.0)
                    .show_ui(ui, |ui| {
                        for st in BuiltInStamp::ALL {
                            if ui
                                .selectable_label(
                                    tool.decal_uri.is_none() && tool.decal_stamp == st,
                                    builtin_stamp_label(st),
                                )
                                .clicked()
                            {
                                tool.decal_stamp = st;
                                tool.decal_uri = None;
                            }
                        }
                    });
                if ui.small_button(t("paint.png") /* 📂 PNG... */).clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter(t("common.png_image") /* PNG Image */, &["png"])
                        .pick_file()
                    {
                        tool.decal_uri = Some(p.to_string_lossy().replace('\\', "/"));
                    }
                }
                ui.label(t("paint.size") /* Size */);
                ui.add(
                    egui::Slider::new(&mut tool.decal_size, DECAL_SIZE_MIN..=DECAL_SIZE_MAX)
                        .max_decimals(2)
                        .clamping(egui::SliderClamping::Always),
                );
                ui.checkbox(&mut tool.decal_pixel_nearest, t("paint.crisp") /* Crisp */);
                ui.weak(t("paint.lmb_click_to_stamp_decal") /* (LMB click to stamp decal) */);
            }
            SplatPaintSubTool::Eyedropper => {
                ui.weak(t("paint.lmb_click_any_painted_baked") /* (LMB click any painted/baked splat to sample color & PBR slot) */);
            }
        }

        if tool.ramp_id.is_some() || tool.footprint.is_some() {
            ui.separator();
            if ui
                .small_button(t("paint.keep_fp_ramp") /* ↺ Keep Fp/Ramp */)
                .on_hover_text(t("paint.clear_eyedropper_sampled_footprint_ramp") /* Clear eyedropper-sampled Footprint/Ramp override so strokes preserve base splat style */)
                .clicked()
            {
                tool.ramp_id = None;
                tool.footprint = None;
            }
        }

        if let Some(eid) = selected_entity {
            ui.separator();
            if ui
                .small_button(t("paint.clear_paint") /* 🧹 Clear Paint */)
                .on_hover_text(t("paint.clear_splatpaintlayercomp_ops_selected_entit") /* Clear SplatPaintLayerComp ops on selected entity (Undoable) */)
                .clicked()
            {
                commands_out.push((EngineCommand::SplatPaintClear { entity: eid }, None));
            }
        }
    });
    cancelled_preview
}

fn project_world_pt(vp: Mat4, rect: egui::Rect, p: Vec3) -> Option<egui::Pos2> {
    let clip: Vec4 = vp * p.extend(1.0);
    if !clip.is_finite() || clip.w <= 1e-5 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.z < -0.1 || ndc.z > 1.1 || ndc.x.abs() > 2.0 || ndc.y.abs() > 2.0 {
        return None;
    }
    Some(egui::pos2(
        rect.min.x + (ndc.x * 0.5 + 0.5) * rect.width(),
        rect.min.y + (0.5 - ndc.y * 0.5) * rect.height(),
    ))
}

fn surface_tangent_basis(normal: Vec3) -> (Vec3, Vec3) {
    let n = if normal.is_finite() && normal.length_squared() > 1e-4 {
        normal.normalize()
    } else {
        Vec3::Y
    };
    let up_ref = if n.y.abs() < 0.92 { Vec3::Y } else { Vec3::X };
    let right = up_ref.cross(n).normalize_or_zero();
    let up = n.cross(right).normalize_or_zero();
    (right, up)
}

/// Interactive Viewport raycast + 3D brush ring / decal projection box overlay + 60 FPS GPU preview.
#[allow(clippy::too_many_arguments)]
pub fn interact_and_draw_splat_paint(
    ui: &mut egui::Ui,
    viewport_rect: egui::Rect,
    resp: &egui::Response,
    camera: &OrbitCamera,
    virt_size: (u32, u32),
    host: &mut EngineHost,
    is_playing: bool,
    tool: &mut SplatPaintToolState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
    preview_dabs_out: &mut Vec<(EntityId, PaintDab, PaintStrokeStyle)>,
) -> SplatPaintInteractionOut {
    let mut out = SplatPaintInteractionOut::default();
    tool.sanitize();
    if is_playing {
        if tool.is_dragging() {
            tool.end_stroke();
            out.cancelled_preview = true;
        }
        return out;
    }

    // Allow Escape key to abort an in-progress brush drag cleanly
    if tool.is_dragging() && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
        tool.end_stroke();
        out.cancelled_preview = true;
        return out;
    }

    let pointer_down = ui.input(|i| i.pointer.primary_down());
    let pointer_released = ui.input(|i| i.pointer.primary_released());

    // Finalize active drag stroke on mouse release -> single Undoable CommandBus commit!
    let mut finalized_stroke = false;
    if tool.is_dragging() && (!pointer_down || pointer_released) {
        finalized_stroke = true;
        if let Some(eid) = tool.stroke_entity.take() {
            let dabs = std::mem::take(&mut tool.stroke_dabs);
            tool.last_local_pos = None;
            if !dabs.is_empty() {
                let op = match tool.sub_tool {
                    SplatPaintSubTool::FlowBrush => {
                        let sdir = if dabs.len() >= 2 {
                            (Vec3::from(dabs.last().unwrap().pos) - Vec3::from(dabs[0].pos))
                                .normalize_or(Vec3::X)
                        } else {
                            Vec3::X
                        };
                        PaintOp::FlowDirection {
                            dabs,
                            stroke_dir: sdir.to_array(),
                            anisotropy: 2.6,
                            strength: tool.opacity.clamp(0.1, 1.0),
                        }
                    }
                    _ => PaintOp::Stroke {
                        dabs,
                        style: tool.build_style(),
                    },
                };
                commands_out.push((
                    EngineCommand::SplatPaintStroke {
                        entity: eid,
                        op,
                    },
                    None,
                ));
            }
        }
    }

    let Some(pointer) = resp.hover_pos().or_else(|| resp.interact_pointer_pos()) else {
        return out;
    };
    if !viewport_rect.contains(pointer) {
        return out;
    }

    let rel = pointer - viewport_rect.min;
    let u = (rel.x / viewport_rect.width().max(1.0)).clamp(0.0, 1.0);
    let v = (rel.y / viewport_rect.height().max(1.0)).clamp(0.0, 1.0);
    let aspect = virt_size.0.max(1) as f32 / virt_size.1.max(1) as f32;
    let (ro, rd) = camera.screen_uv_ray(u, v, aspect);

    let hit = host.raycast_edit_world(ro, rd, 80.0);
    if !hit.hit {
        return out;
    }
    let Some(raw_eid) = hit.entity_id else {
        return out;
    };
    let target_eid = host.resolve_paint_target_entity(raw_eid);
    let hit_w = Vec3::from(hit.position);
    let hit_n = Vec3::from(hit.normal).normalize_or_zero();
    let hit_n = if hit_n.length_squared() > 0.25 {
        hit_n
    } else {
        -rd
    };

    let cam_u = camera.build_uniform(virt_size.0.max(1), virt_size.1.max(1), 0.0);
    let vp = Mat4::from_cols_array_2d(&cam_u.view_proj);
    let painter = ui.painter_at(viewport_rect);
    let col = egui::Color32::from_rgb(tool.color[0], tool.color[1], tool.color[2]);
    let (t_right, t_up) = surface_tangent_basis(hit_n);

    // Compute target entity inverse transform for local-space storage
    let model = host
        .state
        .world
        .hecs_entity(target_eid)
        .and_then(|e| {
            host.state
                .world
                .ecs
                .get::<&GlobalTransform>(e)
                .ok()
                .map(|g| g.0)
        })
        .unwrap_or(Mat4::IDENTITY);
    if !model.is_finite() || model.determinant().abs() <= 1e-8 {
        return out;
    }
    let inv = model.inverse();
    let avg_scale = ((model.x_axis.truncate().length()
        + model.y_axis.truncate().length()
        + model.z_axis.truncate().length())
        / 3.0)
        .max(1e-3);

    match tool.sub_tool {
        SplatPaintSubTool::Brush | SplatPaintSubTool::FlowBrush => {
            // Draw 3D tangent-plane brush ring on surface
            let segs = 28usize;
            let mut pts = Vec::with_capacity(segs + 1);
            for i in 0..=segs {
                let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
                let p = hit_w + (t_right * a.cos() + t_up * a.sin()) * tool.radius;
                if let Some(p2) = project_world_pt(vp, viewport_rect, p) {
                    pts.push(p2);
                }
            }
            if pts.len() >= 2 {
                painter.add(egui::Shape::line(pts, egui::Stroke::new(2.0, col)));
            }
            if let Some(c2) = project_world_pt(vp, viewport_rect, hit_w) {
                painter.circle_filled(c2, 3.0, col);
            }

            let pressed_or_drag = resp.dragged_by(egui::PointerButton::Primary)
                || resp.clicked_by(egui::PointerButton::Primary);
            if !finalized_stroke && pressed_or_drag {
                out.consumed_drag = true;
                let stroke_eid = tool.stroke_entity.unwrap_or(target_eid);
                if stroke_eid == target_eid && tool.stroke_dabs.len() < MAX_PAINT_DABS_PER_STROKE {
                    let local_pos = inv.transform_point3(hit_w);
                    // World -> local normal transform is M^T (inverse of local->world normal matrix (M^-1)^T)!
                    let local_n = model
                        .transpose()
                        .transform_vector3(hit_n)
                        .normalize_or_zero();
                    let local_r = (tool.radius / avg_scale).clamp(0.01, 25.0);
                    let far_enough = tool
                        .last_local_pos
                        .map(|prev| prev.distance(local_pos) >= (local_r * 0.22).max(0.01))
                        .unwrap_or(true);
                    if far_enough && local_pos.is_finite() {
                        let dab = PaintDab {
                            pos: local_pos.to_array(),
                            normal: local_n.to_array(),
                            radius: local_r,
                        };
                        tool.stroke_entity = Some(target_eid);
                        tool.last_local_pos = Some(local_pos);
                        tool.stroke_dabs.push(dab);
                        // If single click (not drag), commit immediately without redundant GPU preview;
                        // otherwise stream 60 FPS GPU preview dab and commit once on release!
                        if resp.clicked_by(egui::PointerButton::Primary) && !pointer_down {
                            let dabs = std::mem::take(&mut tool.stroke_dabs);
                            tool.end_stroke();
                            commands_out.push((
                                EngineCommand::SplatPaintStroke {
                                    entity: target_eid,
                                    op: PaintOp::Stroke {
                                        dabs,
                                        style: tool.build_style(),
                                    },
                                },
                                None,
                            ));
                        } else {
                            preview_dabs_out.push((target_eid, dab, tool.build_style()));
                        }
                    }
                }
            }
        }
        SplatPaintSubTool::SculptInflate | SplatPaintSubTool::SculptErase => {
            if resp.clicked_by(egui::PointerButton::Primary) || resp.dragged_by(egui::PointerButton::Primary) {
                out.consumed_click = true;
                out.consumed_drag = true;
                let local_pos = inv.transform_point3(hit_w);
                let local_r = (tool.radius / avg_scale).clamp(0.02, 20.0);
                let kind = if tool.sub_tool == SplatPaintSubTool::SculptInflate {
                    engine_splat::paint::SplatSculptKind::Inflate
                } else {
                    engine_splat::paint::SplatSculptKind::Erase
                };
                commands_out.push((
                    EngineCommand::SplatPaintStroke {
                        entity: target_eid,
                        op: PaintOp::SculptDisplace {
                            kind,
                            center: local_pos.to_array(),
                            radius: local_r,
                            delta: [0.0, 0.0, 0.0],
                            strength: tool.opacity.clamp(0.1, 1.0),
                        },
                    },
                    Some(format!("splat_sculpt:{}", target_eid.0)),
                ));
            }
        }
        SplatPaintSubTool::Decal => {
            // Draw 3D orthographic decal projection square + normal arrow
            let hs = tool.decal_size;
            let corners_w = [
                hit_w - t_right * hs - t_up * hs,
                hit_w + t_right * hs - t_up * hs,
                hit_w + t_right * hs + t_up * hs,
                hit_w - t_right * hs + t_up * hs,
                hit_w - t_right * hs - t_up * hs,
            ];
            let pts: Vec<egui::Pos2> = corners_w
                .iter()
                .filter_map(|&p| project_world_pt(vp, viewport_rect, p))
                .collect();
            if pts.len() >= 2 {
                painter.add(egui::Shape::line(pts, egui::Stroke::new(2.0, col)));
            }
            if let (Some(a), Some(b)) = (
                project_world_pt(vp, viewport_rect, hit_w),
                project_world_pt(vp, viewport_rect, hit_w + hit_n * (hs * 0.85)),
            ) {
                painter.line_segment([a, b], egui::Stroke::new(1.8, col));
            }

            if resp.clicked_by(egui::PointerButton::Primary) {
                out.consumed_click = true;
                let local_o = inv.transform_point3(hit_w);
                // World -> local normal uses M^T; per-axis local extents preserve true world size under non-uniform scale!
                let raw_r = inv.transform_vector3(t_right);
                let raw_u = inv.transform_vector3(t_up);
                let raw_d = inv.transform_vector3(hit_n);
                let local_f = (-model.transpose().transform_vector3(hit_n)).normalize_or_zero();
                let local_r = (raw_r - local_f * raw_r.dot(local_f)).normalize_or_zero();
                let local_u_cand = (-local_f).cross(local_r).normalize_or_zero();
                let local_u = if local_u_cand.dot(raw_u) < 0.0 {
                    -local_u_cand
                } else {
                    local_u_cand
                };
                let local_sx = (tool.decal_size * raw_r.length()).clamp(0.02, 25.0);
                let local_sy = (tool.decal_size * raw_u.length()).clamp(0.02, 25.0);
                let local_sz = (tool.decal_depth * raw_d.length()).clamp(0.02, 25.0);
                if local_o.is_finite()
                    && local_r.length_squared() > 0.25
                    && local_u.length_squared() > 0.25
                    && local_f.length_squared() > 0.25
                {
                    let op = PaintOp::ProjectionDecal {
                        origin: local_o.to_array(),
                        right: local_r.to_array(),
                        up: local_u.to_array(),
                        forward: local_f.to_array(),
                        half_extents: [local_sx, local_sy, local_sz],
                        normal_fade_cos: 0.25,
                        source_uri: tool.decal_uri.clone(),
                        builtin_stamp: if tool.decal_uri.is_none() {
                            Some(tool.decal_stamp)
                        } else {
                            None
                        },
                        tint: tool.color,
                        opacity: tool.opacity,
                        blend: tool.blend,
                        pixel_nearest: tool.decal_pixel_nearest,
                        ramp_id: tool.ramp_id,
                        footprint: tool.footprint,
                        material_slot: tool.material_slot,
                    };
                    commands_out.push((
                        EngineCommand::SplatPaintStroke {
                            entity: target_eid,
                            op,
                        },
                        None,
                    ));
                }
            }
        }
        SplatPaintSubTool::Eyedropper => {
            if let Some(c2) = project_world_pt(vp, viewport_rect, hit_w) {
                painter.circle_stroke(c2, 7.0, egui::Stroke::new(2.0, egui::Color32::WHITE));
                painter.circle_filled(c2, 3.0, col);
            }
            if resp.clicked_by(egui::PointerButton::Primary) {
                out.consumed_click = true;
                if let Some((rgb, ramp, fp, slot)) = host.sample_splat_at_world(target_eid, hit_w) {
                    tool.color = rgb;
                    tool.ramp_id = Some(ramp);
                    tool.footprint = Some(fp);
                    tool.material_slot = if slot <= 16 { Some(slot as u8) } else { None };
                    tool.sub_tool = SplatPaintSubTool::Brush;
                    let fp_lbl = footprint_shape_label(fp);
                    out.sampled_status = Some(tf("paint.eyedropper_sampled_rgb_r_g", &[("r", &rgb[0]), ("g", &rgb[1]), ("b", &rgb[2]), ("slot", &slot), ("fp_lbl", &fp_lbl)]) /* Eyedropper sampled RGB({r},{g},{b}) slot={slot} fp={fp_lbl} */);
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
    fn splat_paint_tool_defaults_clamping_and_stroke_reset() {
        let mut t = SplatPaintToolState::default();
        assert_eq!(t.sub_tool, SplatPaintSubTool::Brush);
        assert_eq!(t.material_slot, Some(2));
        assert!(!t.is_dragging());

        t.radius = f32::NAN;
        t.opacity = -5.0;
        t.hardness = 99.0;
        t.decal_size = f32::INFINITY;
        t.sanitize();
        assert_eq!(t.radius, PAINT_RADIUS_DEFAULT);
        assert!((t.opacity - 0.05).abs() < 1e-6);
        assert!((t.hardness - 1.0).abs() < 1e-6);
        assert_eq!(t.decal_size, DECAL_SIZE_DEFAULT);

        t.stroke_entity = Some(EntityId(5));
        t.stroke_dabs.push(PaintDab {
            pos: [0.0; 3],
            normal: [0.0, 1.0, 0.0],
            radius: 0.2,
        });
        assert!(t.is_dragging());
        t.end_stroke();
        assert!(!t.is_dragging());
        assert!(t.stroke_dabs.is_empty());
    }
}
