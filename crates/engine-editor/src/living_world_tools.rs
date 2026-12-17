use crate::i18n::{t, tf};
use engine_chemistry::{ElementKind, EnvironmentFieldComp};
use engine_command::command::EngineCommand;
use engine_core::camera::OrbitCamera;
use engine_destruct::DestructibleVoxelComp;
use engine_ecs::components::{EntityId, GlobalTransform};
use engine_ecs::world::GameWorld;
use engine_scene::spatial::raycast_world_sdf;
use engine_terrain::TerrainComp;
use glam::{Mat4, Vec3, Vec4};
use std::path::PathBuf;

pub const CHEM_RADIUS_MIN: f32 = 0.3;
pub const CHEM_RADIUS_MAX: f32 = 8.0;
pub const CHEM_RADIUS_DEFAULT: f32 = 1.2;

pub const CHEM_STRENGTH_MIN: f32 = 0.1;
pub const CHEM_STRENGTH_MAX: f32 = 2.0;
pub const CHEM_STRENGTH_DEFAULT: f32 = 1.0;

pub const DESTRUCT_RADIUS_MIN: f32 = 0.3;
pub const DESTRUCT_RADIUS_MAX: f32 = 5.0;
pub const DESTRUCT_RADIUS_DEFAULT: f32 = 1.0;

pub const DESTRUCT_POWER_MIN: f32 = 1.0;
pub const DESTRUCT_POWER_MAX: f32 = 15.0;
pub const DESTRUCT_POWER_DEFAULT: f32 = 5.0;

/// Ordered list of interactive brush elements exposed in the Studio Chemistry Brush toolbar.
pub const CHEM_BRUSH_ELEMENTS: [ElementKind; 6] = [
    ElementKind::Fire,
    ElementKind::Water,
    ElementKind::Oil,
    ElementKind::Frost,
    ElementKind::Electricity,
    ElementKind::Extinguish,
];

/// Top-level Viewport interaction tab unifying Gizmo selection, Terrain sculpt, Chemistry brush,
/// and Voxel Destruction tools without fighting camera orbit or entity picking.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ViewportToolTab {
    #[default]
    SelectGizmo,
    SplatPaint,
    TerrainSculpt,
    ChemBrush,
    DestructTool,
}

impl ViewportToolTab {
    pub fn label(self) -> &'static str {
        match self {
            ViewportToolTab::SelectGizmo => t("living_world.select") /* Select */,
            ViewportToolTab::SplatPaint => t("living_world.splat_paint") /* Splat Paint */,
            ViewportToolTab::TerrainSculpt => t("living_world.terrain") /* Terrain */,
            ViewportToolTab::ChemBrush => t("living_world.chem_brush") /* Chem Brush */,
            ViewportToolTab::DestructTool => t("living_world.destruct") /* Destruct */,
        }
    }
}

#[inline]
fn clamp_finite(v: f32, min: f32, max: f32, default: f32) -> f32 {
    if v.is_finite() {
        v.clamp(min, max)
    } else {
        default.clamp(min, max)
    }
}

/// Label for an `ElementKind` shown in Studio UI buttons & viewport badges.
pub fn element_label(el: ElementKind) -> &'static str {
    match el {
        ElementKind::Fire => t("living_world.fire") /* 🔥 Fire */,
        ElementKind::Water => t("living_world.water") /* 💧 Water */,
        ElementKind::Oil => t("living_world.oil") /* 🛢 Oil */,
        ElementKind::Frost => t("living_world.frost") /* ❄ Frost */,
        ElementKind::Electricity => t("living_world.electric") /* ⚡ Electric */,
        ElementKind::Extinguish => t("living_world.extinguish") /* 🧯 Extinguish */,
        ElementKind::Wind => t("living_world.wind") /* 💨 Wind */,
        ElementKind::Fuel => t("living_world.fuel") /* 🌿 Fuel */,
    }
}

/// Distinct visual ring color for each chemistry brush element.
pub fn element_ring_color(el: ElementKind) -> egui::Color32 {
    match el {
        ElementKind::Fire => egui::Color32::from_rgb(255, 130, 45),
        ElementKind::Water => egui::Color32::from_rgb(65, 175, 255),
        ElementKind::Oil => egui::Color32::from_rgb(165, 105, 210),
        ElementKind::Frost => egui::Color32::from_rgb(155, 240, 255),
        ElementKind::Electricity => egui::Color32::from_rgb(215, 165, 255),
        ElementKind::Extinguish => egui::Color32::from_rgb(145, 235, 195),
        ElementKind::Wind => egui::Color32::from_rgb(210, 235, 255),
        ElementKind::Fuel => egui::Color32::from_rgb(120, 215, 110),
    }
}

/// Interactive Viewport Elemental Chemistry Brush state.
#[derive(Clone, Debug)]
pub struct ChemBrushState {
    pub active: bool,
    pub element: ElementKind,
    pub radius: f32,
    pub strength: f32,
    pub edit_persistent: bool,
    pub active_stroke_id: u64,
    pub stroke_in_progress: bool,
    pub last_world_xz: Option<[f32; 2]>,
}

impl Default for ChemBrushState {
    fn default() -> Self {
        Self {
            active: false,
            element: ElementKind::Fire,
            radius: CHEM_RADIUS_DEFAULT,
            strength: CHEM_STRENGTH_DEFAULT,
            edit_persistent: true,
            active_stroke_id: 0,
            stroke_in_progress: false,
            last_world_xz: None,
        }
    }
}

impl ChemBrushState {
    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn end_stroke(&mut self) {
        self.stroke_in_progress = false;
        self.last_world_xz = None;
    }

    /// Return finite radius clamped strictly into `[0.3, 8.0]`.
    pub fn clamped_radius(&self) -> f32 {
        clamp_finite(
            self.radius,
            CHEM_RADIUS_MIN,
            CHEM_RADIUS_MAX,
            CHEM_RADIUS_DEFAULT,
        )
    }

    /// Return finite strength clamped strictly into `[0.1, 2.0]`.
    pub fn clamped_strength(&self) -> f32 {
        clamp_finite(
            self.strength,
            CHEM_STRENGTH_MIN,
            CHEM_STRENGTH_MAX,
            CHEM_STRENGTH_DEFAULT,
        )
    }

    /// Clamp all numeric parameters in-place against NaN/Inf/out-of-range values.
    pub fn sanitize(&mut self) {
        self.radius = self.clamped_radius();
        self.strength = self.clamped_strength();
    }
}

/// Side-effect actions triggered by the Chemistry Brush toolbar.
#[derive(Default)]
pub struct ChemToolbarOut {
    pub export_heatmap: Option<PathBuf>,
}

/// Compact Studio Viewport toolbar for the Elemental Chemistry Brush.
pub fn draw_chem_brush_toolbar(
    ui: &mut egui::Ui,
    brush: &mut ChemBrushState,
    is_playing: bool,
    has_chem_field: bool,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> ChemToolbarOut {
    brush.sanitize();
    let mut out = ChemToolbarOut::default();

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.strong(t("living_world.chem_brush_2") /* 🔥 Chem Brush: */);

        if ui.selectable_label(!brush.active, t("living_world.off") /* Off */).clicked() {
            brush.active = false;
            brush.end_stroke();
        }
        for el in CHEM_BRUSH_ELEMENTS {
            let selected = brush.active && brush.element == el;
            let text = egui::RichText::new(element_label(el)).color(if selected {
                element_ring_color(el)
            } else {
                ui.visuals().text_color()
            });
            if ui.selectable_label(selected, text).clicked() {
                brush.active = true;
                brush.element = el;
                brush.end_stroke();
            }
        }

        ui.separator();
        ui.label(t("common.radius") /* Radius */);
        ui.add(
            egui::Slider::new(&mut brush.radius, CHEM_RADIUS_MIN..=CHEM_RADIUS_MAX)
                .max_decimals(2)
                .clamping(egui::SliderClamping::Always),
        );
        ui.label(t("common.strength") /* Strength */);
        ui.add(
            egui::Slider::new(&mut brush.strength, CHEM_STRENGTH_MIN..=CHEM_STRENGTH_MAX)
                .max_decimals(2)
                .clamping(egui::SliderClamping::Always),
        );

        ui.add_enabled_ui(!is_playing, |ui| {
            ui.checkbox(&mut brush.edit_persistent, t("living_world.persistent") /* Persistent */)
                .on_hover_text(t("living_world.when_checked_edit_mode_strokes") /* When checked in Edit mode, strokes commit directly to EnvironmentFieldComp sparse overrides (with Undo/Redo). Uncheck or enter Play mode for transient live simulation. */);
        });

        ui.separator();
        let effective_persistent = !is_playing && brush.edit_persistent;
        if ui
            .add_enabled(
                has_chem_field,
                egui::Button::new(t("living_world.step_15_ticks") /* ⏭ Step 15 Ticks */),
            )
            .on_hover_text(t("living_world.advance_cellular_chemistry_reactions_15") /* Advance cellular chemistry reactions by 15 deterministic ticks */)
            .clicked()
        {
            commands_out.push((
                EngineCommand::ChemistryStep {
                    steps: 15,
                    dt: None,
                    edit_persistent: effective_persistent,
                },
                None,
            ));
        }
        if ui
            .add_enabled(
                has_chem_field,
                egui::Button::new(t("living_world.export_heatmap") /* 🗺 Export Heatmap */),
            )
            .on_hover_text(t("living_world.export_rgba8_diagnostic_heatmap_png") /* Export an RGBA8 diagnostic heatmap PNG of all active elemental layers */)
            .clicked()
        {
            if let Some(p) = rfd::FileDialog::new()
                .set_file_name("chemistry_heatmap.png")
                .add_filter(t("common.png_image") /* PNG Image */, &["png"])
                .save_file()
            {
                out.export_heatmap = Some(p);
            }
        }

        if !has_chem_field {
            ui.colored_label(
                egui::Color32::from_rgb(245, 195, 75),
                t("living_world.no_chemistry_field_scene_click") /* ⚠ No Chemistry Field in scene (click '+ Chemistry Field' in Hierarchy) */,
            );
        } else if brush.active {
            ui.weak(t("living_world.lmb_paint_rmb_pan") /* (LMB paint, RMB pan) */);
        }
    });

    brush.sanitize();
    out
}

/// Destruction tool operating mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DestructToolMode {
    #[default]
    Off,
    /// Play-mode dynamic rigid-body fracture & collapse (`EngineCommand::DestructBlast`).
    Blast,
    /// Edit-mode persistent voxel carving (`EngineCommand::DestructCarve`).
    Carve,
}

impl DestructToolMode {
    pub fn label(self) -> &'static str {
        match self {
            DestructToolMode::Off => t("living_world.off") /* Off */,
            DestructToolMode::Blast => t("living_world.blast_play") /* 💥 Blast (Play) */,
            DestructToolMode::Carve => t("living_world.carve_edit") /* ⛏ Carve (Edit) */,
        }
    }

    pub fn ring_color(self) -> egui::Color32 {
        match self {
            DestructToolMode::Off => egui::Color32::TRANSPARENT,
            DestructToolMode::Blast => egui::Color32::from_rgb(255, 95, 65),
            DestructToolMode::Carve => egui::Color32::from_rgb(255, 205, 85),
        }
    }
}

/// Interactive Viewport Destruction Blast / Carve tool state.
#[derive(Clone, Debug)]
pub struct DestructToolState {
    pub mode: DestructToolMode,
    pub radius: f32,
    pub power: f32,
}

impl Default for DestructToolState {
    fn default() -> Self {
        Self {
            mode: DestructToolMode::Off,
            radius: DESTRUCT_RADIUS_DEFAULT,
            power: DESTRUCT_POWER_DEFAULT,
        }
    }
}

impl DestructToolState {
    pub fn is_active(&self) -> bool {
        self.mode != DestructToolMode::Off
    }

    /// Return finite blast/carve radius clamped strictly into `[0.3, 5.0]`.
    pub fn clamped_radius(&self) -> f32 {
        clamp_finite(
            self.radius,
            DESTRUCT_RADIUS_MIN,
            DESTRUCT_RADIUS_MAX,
            DESTRUCT_RADIUS_DEFAULT,
        )
    }

    /// Return finite blast/carve power clamped strictly into `[1.0, 15.0]`.
    pub fn clamped_power(&self) -> f32 {
        clamp_finite(
            self.power,
            DESTRUCT_POWER_MIN,
            DESTRUCT_POWER_MAX,
            DESTRUCT_POWER_DEFAULT,
        )
    }

    /// Clamp all numeric parameters in-place against NaN/Inf/out-of-range values.
    pub fn sanitize(&mut self) {
        self.radius = self.clamped_radius();
        self.power = self.clamped_power();
    }
}

/// Compact Studio Viewport toolbar for the Voxel Destruction Blast / Carve tool.
pub fn draw_destruct_tool_toolbar(
    ui: &mut egui::Ui,
    tool: &mut DestructToolState,
    is_playing: bool,
    has_destructibles: bool,
) {
    tool.sanitize();
    // Protect Edit snapshot while playing: Carve is Edit-only, so auto-switch to Blast in Play mode.
    if is_playing && tool.mode == DestructToolMode::Carve {
        tool.mode = DestructToolMode::Blast;
    }

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.strong(t("living_world.destruct_tool") /* 💥 Destruct Tool: */);

        if ui
            .selectable_label(tool.mode == DestructToolMode::Off, DestructToolMode::Off.label())
            .clicked()
        {
            tool.mode = DestructToolMode::Off;
        }
        if ui
            .selectable_label(
                tool.mode == DestructToolMode::Blast,
                DestructToolMode::Blast.label(),
            )
            .on_hover_text(t("living_world.click_destructible_voxel_structure_trigger") /* Click a destructible voxel structure to trigger explosive fracture & dynamic rigid collapse */)
            .clicked()
        {
            tool.mode = DestructToolMode::Blast;
        }
        if ui
            .add_enabled(
                !is_playing,
                egui::SelectableLabel::new(
                    tool.mode == DestructToolMode::Carve,
                    DestructToolMode::Carve.label(),
                ),
            )
            .on_hover_text(t("living_world.edit_mode_only_persistently_carve") /* Edit mode only: persistently carve voxel damage into sparse RON overrides (with Undo/Redo) */)
            .clicked()
        {
            tool.mode = DestructToolMode::Carve;
        }

        ui.separator();
        ui.label(t("common.radius") /* Radius */);
        ui.add(
            egui::Slider::new(&mut tool.radius, DESTRUCT_RADIUS_MIN..=DESTRUCT_RADIUS_MAX)
                .max_decimals(2)
                .clamping(egui::SliderClamping::Always),
        );
        ui.label(t("living_world.power") /* Power */);
        ui.add(
            egui::Slider::new(&mut tool.power, DESTRUCT_POWER_MIN..=DESTRUCT_POWER_MAX)
                .max_decimals(1)
                .clamping(egui::SliderClamping::Always),
        );

        if !has_destructibles {
            ui.colored_label(
                egui::Color32::from_rgb(245, 195, 75),
                t("living_world.no_destructible_voxel_scene_spawn") /* ⚠ No Destructible Voxel in scene (spawn '+ Watchtower' / '+ WoodenBridge' / '+ OilBarrel') */,
            );
        } else if tool.is_active() {
            ui.weak(t("living_world.lmb_click_voxel_structure_lmb") /* (LMB click voxel structure, LMB drag orbit, RMB pan) */);
        }
    });

    tool.sanitize();
}

/// Result of per-frame Destruction tool viewport interaction.
#[derive(Copy, Clone, Debug, Default)]
pub struct DestructInteractionOut {
    pub consumed_click: bool,
    pub hovered_destructible: Option<EntityId>,
}

fn project_world_pt(vp: Mat4, viewport_rect: egui::Rect, p: Vec3) -> Option<egui::Pos2> {
    if !p.is_finite() {
        return None;
    }
    let clip: Vec4 = vp * p.extend(1.0);
    if !clip.is_finite() || clip.w.abs() < 1e-5 || clip.w < 0.0 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if ndc.z < -1.0 || ndc.z > 1.2 {
        return None;
    }
    let sx = viewport_rect.min.x + (ndc.x * 0.5 + 0.5) * viewport_rect.width();
    let sy = viewport_rect.min.y + (0.5 - ndc.y * 0.5) * viewport_rect.height();
    Some(egui::pos2(sx, sy))
}

/// Find the first active `EnvironmentFieldComp` entity in `world`.
pub fn find_active_chemistry_entity(world: &GameWorld) -> Option<EntityId> {
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        if let Some(e) = world.hecs_entity(id) {
            if world.ecs.get::<&EnvironmentFieldComp>(e).is_ok() {
                return Some(id);
            }
        }
    }
    None
}

/// Returns true if `world` contains at least one active `DestructibleVoxelComp` entity.
pub fn has_active_destructible_entity(world: &GameWorld) -> bool {
    world.entity_ids().iter().any(|&id| {
        world.is_effective_active(id)
            && world
                .hecs_entity(id)
                .map(|e| world.ecs.get::<&DestructibleVoxelComp>(e).is_ok())
                .unwrap_or(false)
    })
}

/// Sample the highest active `TerrainComp` height at `(wx, wz)`, falling back to `fallback_y`.
fn sample_surface_y_for_ring(world: &GameWorld, wx: f32, wz: f32, fallback_y: f32) -> f32 {
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        let Ok(tc) = world.ecs.get::<&TerrainComp>(e) else {
            continue;
        };
        let global = world
            .ecs
            .get::<&GlobalTransform>(e)
            .map(|g| g.0)
            .unwrap_or(Mat4::IDENTITY);
        let s = tc.sample_world(global, wx, wz);
        if s.height.is_finite() {
            return s.height;
        }
    }
    fallback_y
}

/// Raycast the scene under the viewport cursor using `raycast_world_sdf`, render a 3D elemental
/// brush ring preview, and emit `EngineCommand::ChemistryInject` on LMB click / drag.
/// Returns `true` when the brush consumed the primary pointer (suppressing camera orbit / pick).
#[allow(clippy::too_many_arguments)]
pub fn interact_and_draw_chem_brush(
    ui: &mut egui::Ui,
    viewport_rect: egui::Rect,
    resp: &egui::Response,
    camera: &OrbitCamera,
    virt_size: (u32, u32),
    world: &GameWorld,
    is_playing: bool,
    brush: &mut ChemBrushState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> bool {
    brush.sanitize();
    if !brush.is_active() {
        brush.end_stroke();
        return false;
    }

    let chem_entity = find_active_chemistry_entity(world);
    let pointer_down = ui.input(|i| i.pointer.primary_down());
    if !pointer_down {
        brush.end_stroke();
    }

    let Some(pointer_pos) = resp.hover_pos().or_else(|| {
        if pointer_down && resp.dragged_by(egui::PointerButton::Primary) {
            resp.interact_pointer_pos()
        } else {
            None
        }
    }) else {
        return false;
    };
    if !viewport_rect.contains(pointer_pos) {
        return false;
    }

    let w = viewport_rect.width().max(1.0);
    let h = viewport_rect.height().max(1.0);
    let u = ((pointer_pos.x - viewport_rect.min.x) / w).clamp(0.0, 1.0);
    let v = ((pointer_pos.y - viewport_rect.min.y) / h).clamp(0.0, 1.0);
    let aspect = (virt_size.0.max(1) as f32) / (virt_size.1.max(1) as f32);
    let (ro, rd) = camera.screen_uv_ray(u, v, aspect);
    if !ro.is_finite() || !rd.is_finite() || rd.length_squared() < 1e-6 {
        return brush.stroke_in_progress;
    }

    let rhit = raycast_world_sdf(world, ro, rd, 240.0);
    let (hit_w, hit_n) = if rhit.hit {
        let p = Vec3::from(rhit.position);
        let n = Vec3::from(rhit.normal).normalize_or_zero();
        (
            p,
            if n.length_squared() > 0.25 { n } else { Vec3::Y },
        )
    } else if rd.y.abs() > 1e-4 {
        let t = -ro.y / rd.y;
        if (0.1..=240.0).contains(&t) {
            (ro + rd * t, Vec3::Y)
        } else {
            return brush.stroke_in_progress;
        }
    } else {
        return brush.stroke_in_progress;
    };
    if !hit_w.is_finite() {
        return brush.stroke_in_progress;
    }

    let radius = brush.clamped_radius();
    let strength = brush.clamped_strength();
    let ring_col = element_ring_color(brush.element);
    let inner_col =
        egui::Color32::from_rgba_unmultiplied(ring_col.r(), ring_col.g(), ring_col.b(), 135);

    let painter = ui.painter_at(viewport_rect);
    let cam_u = camera.build_uniform(virt_size.0.max(1), virt_size.1.max(1), 0.0);
    let vp = Mat4::from_cols_array_2d(&cam_u.view_proj);

    let draw_ring = |r_world: f32, stroke: egui::Stroke| {
        let segs = 28usize;
        let mut pts = Vec::with_capacity(segs + 1);
        for i in 0..=segs {
            let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let wx = hit_w.x + r_world * a.cos();
            let wz = hit_w.z + r_world * a.sin();
            let wy = sample_surface_y_for_ring(world, wx, wz, hit_w.y) + 0.05;
            if let Some(p2) = project_world_pt(vp, viewport_rect, Vec3::new(wx, wy, wz)) {
                pts.push(p2);
            }
        }
        if pts.len() >= 2 {
            painter.add(egui::Shape::line(pts, stroke));
        }
    };

    draw_ring(radius, egui::Stroke::new(2.0, ring_col));
    draw_ring(radius * 0.5, egui::Stroke::new(1.2, inner_col));
    if let (Some(c2), Some(tip2)) = (
        project_world_pt(vp, viewport_rect, hit_w),
        project_world_pt(vp, viewport_rect, hit_w + hit_n * 0.55),
    ) {
        painter.circle_filled(c2, 3.5, ring_col);
        painter.line_segment([c2, tip2], egui::Stroke::new(1.8, egui::Color32::WHITE));
        let el_label = element_label(brush.element);
        painter.text(
            c2 + egui::vec2(8.0, -14.0),
            egui::Align2::LEFT_CENTER,
            tf("living_world.el_label_r_radius", &[("el_label", &el_label), ("radius", &format!("{:.1}", radius))]) /* {el_label} r={radius} */,
            egui::FontId::proportional(11.0),
            ring_col,
        );
    }

    let active_press = pointer_down
        && (resp.drag_started_by(egui::PointerButton::Primary)
            || resp.dragged_by(egui::PointerButton::Primary)
            || resp.is_pointer_button_down_on());
    if active_press && chem_entity.is_some() {
        if !brush.stroke_in_progress {
            brush.active_stroke_id = brush.active_stroke_id.wrapping_add(1);
            brush.stroke_in_progress = true;
            brush.last_world_xz = None;
        }
        let moved_enough = match brush.last_world_xz {
            None => true,
            Some(prev) => {
                let d = (hit_w.x - prev[0]).hypot(hit_w.z - prev[1]);
                d >= (radius * 0.18).max(0.06)
            }
        };
        if moved_enough {
            brush.last_world_xz = Some([hit_w.x, hit_w.z]);
            let effective_persistent = !is_playing && brush.edit_persistent;
            let coalesce = if effective_persistent {
                Some(format!("chem_brush:{}", brush.active_stroke_id))
            } else {
                None
            };
            commands_out.push((
                EngineCommand::ChemistryInject {
                    entity: chem_entity,
                    pos_xz: [hit_w.x, hit_w.z],
                    radius,
                    element: brush.element,
                    strength,
                    edit_persistent: effective_persistent,
                },
                coalesce,
            ));
        }
        return true;
    }

    brush.stroke_in_progress
}

/// Raycast the scene via exact 3D DDA (`raycast_world_sdf`), draw a 3D blast/carve wireframe sphere
/// over hovered `DestructibleVoxelComp` entities, and dispatch `EngineCommand::DestructBlast` or
/// `EngineCommand::DestructCarve` on primary click without interfering with LMB camera orbit drag.
#[allow(clippy::too_many_arguments)]
pub fn interact_and_draw_destruct_tool(
    ui: &mut egui::Ui,
    viewport_rect: egui::Rect,
    resp: &egui::Response,
    camera: &OrbitCamera,
    virt_size: (u32, u32),
    world: &GameWorld,
    is_playing: bool,
    tool: &mut DestructToolState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> DestructInteractionOut {
    tool.sanitize();
    let mut out = DestructInteractionOut::default();
    if !tool.is_active() {
        return out;
    }

    let Some(pointer_pos) = resp.hover_pos().or_else(|| resp.interact_pointer_pos()) else {
        return out;
    };
    if !viewport_rect.contains(pointer_pos) {
        return out;
    }

    let w = viewport_rect.width().max(1.0);
    let h = viewport_rect.height().max(1.0);
    let u = ((pointer_pos.x - viewport_rect.min.x) / w).clamp(0.0, 1.0);
    let v = ((pointer_pos.y - viewport_rect.min.y) / h).clamp(0.0, 1.0);
    let aspect = (virt_size.0.max(1) as f32) / (virt_size.1.max(1) as f32);
    let (ro, rd) = camera.screen_uv_ray(u, v, aspect);
    if !ro.is_finite() || !rd.is_finite() || rd.length_squared() < 1e-6 {
        return out;
    }

    let rhit = raycast_world_sdf(world, ro, rd, 240.0);
    if !rhit.hit {
        return out;
    }

    let hit_w = Vec3::from(rhit.position);
    if !hit_w.is_finite() {
        return out;
    }

    let destruct_target = rhit.entity_id.filter(|&eid| {
        world.is_effective_active(eid)
            && world
                .hecs_entity(eid)
                .map(|e| world.ecs.get::<&DestructibleVoxelComp>(e).is_ok())
                .unwrap_or(false)
    });
    out.hovered_destructible = destruct_target;

    let painter = ui.painter_at(viewport_rect);
    let cam_u = camera.build_uniform(virt_size.0.max(1), virt_size.1.max(1), 0.0);
    let vp = Mat4::from_cols_array_2d(&cam_u.view_proj);
    let radius = tool.clamped_radius();
    let power = tool.clamped_power();

    if let Some(target_id) = destruct_target {
        let col = tool.mode.ring_color();
        let faint = egui::Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 150);

        // Draw 3 orthogonal wireframe rings representing the 3D blast/carve sphere
        let draw_plane_ring = |axis_u: Vec3, axis_v: Vec3, stroke: egui::Stroke| {
            let segs = 24usize;
            let mut pts = Vec::with_capacity(segs + 1);
            for i in 0..=segs {
                let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
                let p = hit_w + (axis_u * a.cos() + axis_v * a.sin()) * radius;
                if let Some(p2) = project_world_pt(vp, viewport_rect, p) {
                    pts.push(p2);
                }
            }
            if pts.len() >= 2 {
                painter.add(egui::Shape::line(pts, stroke));
            }
        };
        draw_plane_ring(Vec3::X, Vec3::Z, egui::Stroke::new(2.0, col));
        draw_plane_ring(Vec3::X, Vec3::Y, egui::Stroke::new(1.3, faint));
        draw_plane_ring(Vec3::Z, Vec3::Y, egui::Stroke::new(1.3, faint));

        if let Some(c2) = project_world_pt(vp, viewport_rect, hit_w) {
            painter.circle_filled(c2, 4.0, col);
            let target_name = rhit
                .entity_name
                .as_deref()
                .unwrap_or_else(|| t("living_world.voxel") /* Voxel */);
            let mode_label = tool.mode.label();
            painter.text(
                c2 + egui::vec2(8.0, -14.0),
                egui::Align2::LEFT_CENTER,
                tf("living_world.mode_label_target_id_target", &[("mode_label", &mode_label), ("target_id", &target_id.0), ("target_name", &target_name), ("radius", &format!("{:.1}", radius)), ("power", &format!("{:.1}", power))]) /* {mode_label} #{target_id} {target_name} (r={radius}, p={power}) */,
                egui::FontId::proportional(11.0),
                col,
            );
        }

        if resp.clicked_by(egui::PointerButton::Primary) {
            let effective_mode = if is_playing && tool.mode == DestructToolMode::Carve {
                DestructToolMode::Blast
            } else {
                tool.mode
            };
            match effective_mode {
                DestructToolMode::Blast => {
                    commands_out.push((
                        EngineCommand::DestructBlast {
                            entity: Some(target_id),
                            world_center: hit_w.to_array(),
                            radius,
                            power,
                            edit_persistent: false,
                        },
                        None,
                    ));
                    out.consumed_click = true;
                }
                DestructToolMode::Carve => {
                    commands_out.push((
                        EngineCommand::DestructCarve {
                            entity: target_id,
                            world_center: hit_w.to_array(),
                            radius,
                            power,
                        },
                        None,
                    ));
                    out.consumed_click = true;
                }
                DestructToolMode::Off => {}
            }
        }
    } else if let Some(c2) = project_world_pt(vp, viewport_rect, hit_w) {
        // Subtle muted reticle showing hit surface is not a DestructibleVoxelComp
        let muted = egui::Color32::from_rgba_unmultiplied(160, 165, 180, 140);
        painter.circle_stroke(c2, 5.0, egui::Stroke::new(1.2, muted));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chem_brush_defaults_and_clamping_guard_nan_inf_and_bounds() {
        let mut brush = ChemBrushState::default();
        assert!(!brush.is_active());
        assert_eq!(brush.element, ElementKind::Fire);
        assert!((brush.radius - CHEM_RADIUS_DEFAULT).abs() < 1e-6);
        assert!((brush.strength - CHEM_STRENGTH_DEFAULT).abs() < 1e-6);
        assert!(brush.edit_persistent);
        assert_eq!(CHEM_BRUSH_ELEMENTS.len(), 6);

        // Out-of-bounds low/high clamping
        brush.radius = -10.0;
        brush.strength = 0.0;
        brush.sanitize();
        assert_eq!(brush.radius, CHEM_RADIUS_MIN);
        assert_eq!(brush.strength, CHEM_STRENGTH_MIN);

        brush.radius = 999.0;
        brush.strength = 42.0;
        brush.sanitize();
        assert_eq!(brush.radius, CHEM_RADIUS_MAX);
        assert_eq!(brush.strength, CHEM_STRENGTH_MAX);

        // NaN / Inf resilience
        brush.radius = f32::NAN;
        brush.strength = f32::INFINITY;
        brush.sanitize();
        assert!(brush.radius.is_finite());
        assert!(brush.strength.is_finite());
        assert_eq!(brush.radius, CHEM_RADIUS_DEFAULT);
        assert_eq!(brush.strength, CHEM_STRENGTH_DEFAULT);

        brush.radius = f32::NEG_INFINITY;
        brush.strength = f32::NAN;
        assert_eq!(brush.clamped_radius(), CHEM_RADIUS_DEFAULT);
        assert_eq!(brush.clamped_strength(), CHEM_STRENGTH_DEFAULT);

        // Stroke lifecycle reset
        brush.stroke_in_progress = true;
        brush.last_world_xz = Some([1.5, -2.0]);
        brush.end_stroke();
        assert!(!brush.stroke_in_progress);
        assert!(brush.last_world_xz.is_none());
    }

    #[test]
    fn destruct_tool_defaults_and_clamping_guard_nan_inf_and_bounds() {
        let mut tool = DestructToolState::default();
        assert!(!tool.is_active());
        assert_eq!(tool.mode, DestructToolMode::Off);
        assert!((tool.radius - DESTRUCT_RADIUS_DEFAULT).abs() < 1e-6);
        assert!((tool.power - DESTRUCT_POWER_DEFAULT).abs() < 1e-6);

        // Bounds clamping
        tool.radius = 0.0;
        tool.power = -5.0;
        tool.sanitize();
        assert_eq!(tool.radius, DESTRUCT_RADIUS_MIN);
        assert_eq!(tool.power, DESTRUCT_POWER_MIN);

        tool.radius = 100.0;
        tool.power = 500.0;
        tool.sanitize();
        assert_eq!(tool.radius, DESTRUCT_RADIUS_MAX);
        assert_eq!(tool.power, DESTRUCT_POWER_MAX);

        // NaN / Inf resilience
        tool.radius = f32::NAN;
        tool.power = f32::NEG_INFINITY;
        tool.sanitize();
        assert!(tool.radius.is_finite());
        assert!(tool.power.is_finite());
        assert_eq!(tool.radius, DESTRUCT_RADIUS_DEFAULT);
        assert_eq!(tool.power, DESTRUCT_POWER_DEFAULT);

        tool.mode = DestructToolMode::Blast;
        assert!(tool.is_active());
        tool.mode = DestructToolMode::Carve;
        assert!(tool.is_active());
    }

    #[test]
    fn all_chem_brush_elements_have_labels_and_visible_colors() {
        for el in CHEM_BRUSH_ELEMENTS {
            assert!(!element_label(el).is_empty());
            let c = element_ring_color(el);
            assert_eq!(c.a(), 255);
        }
    }

    #[test]
    fn world_lookup_helpers_respect_entity_active_flag() {
        use engine_destruct::VoxelRecipe;
        use engine_ecs::world::EntityBlueprint;

        engine_scene::plugins::ensure_builtin_components_registered();
        let mut world = GameWorld::default();
        assert!(find_active_chemistry_entity(&world).is_none());
        assert!(!has_active_destructible_entity(&world));

        let chem_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "ChemField".into(),
                active: false,
                ..Default::default()
            }
            .with_comp("environment_field", &EnvironmentFieldComp::default()),
        );
        assert!(find_active_chemistry_entity(&world).is_none());

        let _ = world.patch_entity(
            chem_id,
            engine_ecs::world::EntityPatch {
                active: Some(true),
                ..Default::default()
            },
        );
        assert_eq!(find_active_chemistry_entity(&world), Some(chem_id));

        let vox_id = world.spawn_blueprint(
            EntityBlueprint {
                name: "Tower".into(),
                active: true,
                ..Default::default()
            }
            .with_comp(
                "destructible_voxel",
                &DestructibleVoxelComp::new(
                    VoxelRecipe::OilBarrel {
                        radius_vox: 2,
                        height: 6,
                    },
                    0.18,
                ),
            ),
        );
        assert!(has_active_destructible_entity(&world));

        let _ = world.patch_entity(
            vox_id,
            engine_ecs::world::EntityPatch {
                active: Some(false),
                ..Default::default()
            },
        );
        assert!(!has_active_destructible_entity(&world));
    }

    #[test]
    fn living_world_inspectors_are_registered_and_support_add_remove() {
        use crate::inspector::components_ui::registered_component_inspectors;
        use engine_ecs::world::EntityBlueprint;

        let inspectors = registered_component_inspectors();
        let bp = EntityBlueprint::default();

        for type_id in ["pcg_world", "environment_field", "destructible_voxel"] {
            let insp = inspectors
                .iter()
                .find(|i| i.type_id() == type_id)
                .unwrap_or_else(|| panic!("Missing registered inspector '{type_id}'"));
            assert!(!insp.is_present(&bp));
            assert!(insp.removable());

            let add_patch = insp.add_default(&bp, 42);
            let rm_patch = insp.remove();
            assert!(matches!(add_patch.components.get(type_id), Some(Some(_))));
            assert!(matches!(rm_patch.components.get(type_id), Some(None)));
            if type_id == "environment_field" {
                assert!(insp.interactive_in_play());
            }
        }
    }
}
