use crate::i18n::t;
use engine_command::command::EngineCommand;
use engine_core::camera::OrbitCamera;
use engine_ecs::components::{EntityId, GlobalTransform};
use engine_ecs::world::GameWorld;
use engine_terrain::{BiomeLayer, TerrainBrushKind, TerrainBrushOp, TerrainComp};
use glam::{Mat4, Vec3, Vec4};

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum TerrainBrushMode {
    #[default]
    Off,
    Raise,
    Lower,
    Smooth,
    Flatten,
    Terrace,
    PaintBiome,
    StampCrater,
}

impl TerrainBrushMode {
    pub const ALL: [TerrainBrushMode; 8] = [
        TerrainBrushMode::Off,
        TerrainBrushMode::Raise,
        TerrainBrushMode::Lower,
        TerrainBrushMode::Smooth,
        TerrainBrushMode::Flatten,
        TerrainBrushMode::Terrace,
        TerrainBrushMode::PaintBiome,
        TerrainBrushMode::StampCrater,
    ];

    pub fn label(self) -> &'static str {
        match self {
            TerrainBrushMode::Off => t("terrain_tool.off") /* Off */,
            TerrainBrushMode::Raise => t("terrain_tool.raise") /* ▲ Raise */,
            TerrainBrushMode::Lower => t("terrain_tool.lower") /* ▼ Lower */,
            TerrainBrushMode::Smooth => t("terrain_tool.smooth") /* 〰 Smooth */,
            TerrainBrushMode::Flatten => t("terrain_tool.flatten") /* ▬ Flatten */,
            TerrainBrushMode::Terrace => t("terrain_tool.terrace") /* ▤ Terrace */,
            TerrainBrushMode::PaintBiome => t("terrain_tool.paint") /* 🎨 Paint */,
            TerrainBrushMode::StampCrater => t("terrain_tool.crater") /* 💥 Crater */,
        }
    }

    pub fn to_brush_kind(self, shift_held: bool) -> Option<TerrainBrushKind> {
        match self {
            TerrainBrushMode::Off => None,
            TerrainBrushMode::Raise => Some(if shift_held {
                TerrainBrushKind::Lower
            } else {
                TerrainBrushKind::Raise
            }),
            TerrainBrushMode::Lower => Some(if shift_held {
                TerrainBrushKind::Raise
            } else {
                TerrainBrushKind::Lower
            }),
            TerrainBrushMode::Smooth => Some(TerrainBrushKind::Smooth),
            TerrainBrushMode::Flatten => Some(TerrainBrushKind::Flatten),
            TerrainBrushMode::Terrace => Some(TerrainBrushKind::Terrace),
            TerrainBrushMode::PaintBiome => Some(TerrainBrushKind::PaintBiome),
            TerrainBrushMode::StampCrater => Some(TerrainBrushKind::StampCrater),
        }
    }

    pub fn ring_color(self) -> egui::Color32 {
        match self {
            TerrainBrushMode::Off => egui::Color32::TRANSPARENT,
            TerrainBrushMode::Raise => egui::Color32::from_rgb(95, 240, 145),
            TerrainBrushMode::Lower => egui::Color32::from_rgb(255, 130, 95),
            TerrainBrushMode::Smooth => egui::Color32::from_rgb(110, 210, 255),
            TerrainBrushMode::Flatten => egui::Color32::from_rgb(255, 225, 95),
            TerrainBrushMode::Terrace => egui::Color32::from_rgb(210, 155, 255),
            TerrainBrushMode::PaintBiome => egui::Color32::from_rgb(255, 155, 220),
            TerrainBrushMode::StampCrater => egui::Color32::from_rgb(255, 85, 85),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TerrainBrushUiState {
    pub mode: TerrainBrushMode,
    pub radius: f32,
    pub strength: f32,
    pub biome_id: u8,
    pub terrace_step: f32,
    pub active_stroke_id: u64,
    pub stroke_in_progress: bool,
    pub last_local_xz: Option<[f32; 2]>,
    pub flatten_target_h: Option<f32>,
}

impl Default for TerrainBrushUiState {
    fn default() -> Self {
        Self {
            mode: TerrainBrushMode::Off,
            radius: 1.25,
            strength: 0.28,
            biome_id: 2, // RockCliff
            terrace_step: 0.42,
            active_stroke_id: 0,
            stroke_in_progress: false,
            last_local_xz: None,
            flatten_target_h: None,
        }
    }
}

impl TerrainBrushUiState {
    pub fn is_active(&self) -> bool {
        self.mode != TerrainBrushMode::Off
    }

    pub fn end_stroke(&mut self) {
        self.stroke_in_progress = false;
        self.last_local_xz = None;
        self.flatten_target_h = None;
    }
}

fn biome_display_name(name: &str) -> &str {
    match name {
        "Grass" => t("terrain_tool.grass") /* Grass */,
        "DirtPath" => t("terrain_tool.dirtpath") /* DirtPath */,
        "RockCliff" => t("terrain_tool.rockcliff") /* RockCliff */,
        "SandShore" => t("terrain_tool.sandshore") /* SandShore */,
        "SnowPeak" => t("terrain_tool.snowpeak") /* SnowPeak */,
        "RiverBed" => t("terrain_tool.riverbed") /* RiverBed */,
        other => other,
    }
}

/// Compact Studio Viewport toolbar displayed whenever a `TerrainComp` entity is selected in Edit mode.
pub fn draw_terrain_brush_toolbar(
    ui: &mut egui::Ui,
    brush: &mut TerrainBrushUiState,
    biomes: &[BiomeLayer],
) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        ui.strong(t("terrain_tool.terrain_brush") /* 🏔 Terrain Brush: */);
        for m in TerrainBrushMode::ALL {
            if ui.selectable_label(brush.mode == m, m.label()).clicked() {
                brush.mode = m;
                brush.end_stroke();
            }
        }
        if brush.is_active() {
            ui.separator();
            ui.label(t("common.radius") /* Radius */);
            ui.add(
                egui::DragValue::new(&mut brush.radius)
                    .speed(0.05)
                    .range(0.15..=8.0)
                    .max_decimals(2),
            );
            ui.label(t("common.strength") /* Strength */);
            ui.add(
                egui::DragValue::new(&mut brush.strength)
                    .speed(0.02)
                    .range(0.02..=2.5)
                    .max_decimals(2),
            );
            if brush.mode == TerrainBrushMode::Terrace {
                ui.label(t("terrain_tool.step") /* Step */);
                ui.add(
                    egui::DragValue::new(&mut brush.terrace_step)
                        .speed(0.02)
                        .range(0.1..=2.0)
                        .max_decimals(2),
                );
            }
            if brush.mode == TerrainBrushMode::PaintBiome && !biomes.is_empty() {
                let max_id = biomes.len().saturating_sub(1) as u8;
                if brush.biome_id > max_id {
                    brush.biome_id = 0;
                }
                let sel_name = biomes
                    .get(brush.biome_id as usize)
                    .map(|b| biome_display_name(&b.name))
                    .unwrap_or_else(|| t("terrain_tool.biome") /* Biome */);
                egui::ComboBox::from_id_salt("terrain_brush_biome_combo")
                    .width(105.0)
                    .selected_text(format!("{}: {}", brush.biome_id, sel_name))
                    .show_ui(ui, |ui| {
                        for (idx, b) in biomes.iter().enumerate() {
                            let c = egui::Color32::from_rgb(b.color[0], b.color[1], b.color[2]);
                            ui.selectable_value(
                                &mut brush.biome_id,
                                idx as u8,
                                egui::RichText::new(format!(
                                    "■ {}: {}",
                                    idx,
                                    biome_display_name(&b.name)
                                ))
                                .color(c),
                            );
                        }
                    });
            }
            ui.weak(t("terrain_tool.lmb_sculpt_shift_invert_rmb") /* (LMB sculpt, Shift invert, RMB pan) */);
        }
    });
}

/// Perform 3D terrain raycast under the Viewport cursor, draw a surface-conforming 3D brush ring
/// + normal needle, and emit coalesced `EngineCommand::TerrainBrushStroke` commands on LMB drag.
/// Returns `true` when the brush consumed the primary pointer (suppressing camera orbit / pick).
#[allow(clippy::too_many_arguments)]
pub fn interact_and_draw_terrain_brush(
    ui: &mut egui::Ui,
    viewport_rect: egui::Rect,
    resp: &egui::Response,
    camera: &OrbitCamera,
    virt_size: (u32, u32),
    world: &GameWorld,
    terrain_id: EntityId,
    brush: &mut TerrainBrushUiState,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) -> bool {
    if !brush.is_active() || !world.is_effective_active(terrain_id) {
        brush.end_stroke();
        return false;
    }
    let Some(e) = world.hecs_entity(terrain_id) else {
        brush.end_stroke();
        return false;
    };
    let Ok(tc) = world.ecs.get::<&TerrainComp>(e) else {
        brush.end_stroke();
        return false;
    };
    let global = world
        .ecs
        .get::<&GlobalTransform>(e)
        .map(|g| g.0)
        .unwrap_or(Mat4::IDENTITY);

    let pointer_down = ui.input(|i| i.pointer.primary_down());
    let shift_held = ui.input(|i| i.modifiers.shift);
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

    // Borrow cached grid (or materialize once) and reuse across raycast + outer/inner ring samples!
    let grid = tc.grid_cow();
    let Some(hit) = TerrainComp::raycast_with_grid(&grid, global, ro, rd, 240.0) else {
        return brush.stroke_in_progress;
    };
    let hit_w = Vec3::from(hit.position);
    let hit_n = Vec3::from(hit.normal).normalize_or_zero();

    // Compute terrain-local coordinates & scaled brush radius BEFORE drawing rings so the preview
    // matches the exact sculpted footprint even on non-uniformly scaled or tilted terrains!
    let inv = if global.is_finite() && global.determinant().abs() > 1e-8 {
        global.inverse()
    } else {
        Mat4::IDENTITY
    };
    let lp = inv.transform_point3(hit_w);
    let sx = global.x_axis.truncate().length().max(1e-3);
    let sy = global.y_axis.truncate().length().max(1e-3);
    let sz = global.z_axis.truncate().length().max(1e-3);
    let local_r = (brush.radius / ((sx + sz) * 0.5)).max(0.1);
    let local_s = match brush.mode {
        TerrainBrushMode::Raise | TerrainBrushMode::Lower | TerrainBrushMode::StampCrater => {
            (brush.strength / sy).max(0.01)
        }
        _ => brush.strength.max(0.01),
    };

    // Draw surface-conforming 3D outer + inner falloff brush rings & normal needle over Viewport
    let painter = ui.painter_at(viewport_rect);
    let cam_u = camera.build_uniform(virt_size.0.max(1), virt_size.1.max(1), 0.0);
    let vp = glam::Mat4::from_cols_array_2d(&cam_u.view_proj);
    let project_pt = |p: Vec3| -> Option<egui::Pos2> {
        let clip: Vec4 = vp * p.extend(1.0);
        if clip.w.abs() < 1e-5 || clip.w < 0.0 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.z < -1.0 || ndc.z > 1.2 {
            return None;
        }
        let sx_p = viewport_rect.min.x + (ndc.x * 0.5 + 0.5) * viewport_rect.width();
        let sy_p = viewport_rect.min.y + (0.5 - ndc.y * 0.5) * viewport_rect.height();
        Some(egui::pos2(sx_p, sy_p))
    };

    let min_x = grid.origin_x();
    let max_x = min_x + grid.world_size_x();
    let min_z = grid.origin_z();
    let max_z = min_z + grid.world_size_z();
    let draw_local_ring = |r_local: f32, stroke: egui::Stroke| {
        let segs = 28usize;
        let mut pts: Vec<egui::Pos2> = Vec::with_capacity(segs + 1);
        for i in 0..=segs {
            let a = (i as f32 / segs as f32) * std::f32::consts::TAU;
            let lx = (lp.x + r_local * a.cos()).clamp(min_x, max_x);
            let lz = (lp.z + r_local * a.sin()).clamp(min_z, max_z);
            let ly = grid.sample_height(lx, lz);
            let wp = global.transform_point3(Vec3::new(lx, ly, lz)) + hit_n * 0.04;
            if let Some(p2) = project_pt(wp) {
                pts.push(p2);
            }
        }
        if pts.len() >= 2 {
            painter.add(egui::Shape::line(pts, stroke));
        }
    };

    let ring_col = brush.mode.ring_color();
    let inner_ratio = if brush.mode == TerrainBrushMode::StampCrater {
        0.72
    } else {
        0.50
    };
    let inner_col = egui::Color32::from_rgba_unmultiplied(
        ring_col.r(),
        ring_col.g(),
        ring_col.b(),
        140,
    );
    draw_local_ring(local_r, egui::Stroke::new(2.0, ring_col));
    draw_local_ring(local_r * inner_ratio, egui::Stroke::new(1.2, inner_col));
    if let (Some(c2), Some(tip2)) = (project_pt(hit_w), project_pt(hit_w + hit_n * 0.65)) {
        painter.circle_filled(c2, 3.5, ring_col);
        painter.line_segment([c2, tip2], egui::Stroke::new(2.0, egui::Color32::WHITE));
    }

    // Emit coalesced `TerrainBrushStroke` strictly while primary button is held down (never on mouse-up!)
    let active_press = pointer_down
        && (resp.drag_started_by(egui::PointerButton::Primary)
            || resp.dragged_by(egui::PointerButton::Primary)
            || resp.is_pointer_button_down_on());
    if active_press {
        if !brush.stroke_in_progress {
            brush.active_stroke_id = brush.active_stroke_id.wrapping_add(1);
            brush.stroke_in_progress = true;
            brush.last_local_xz = None;
            brush.flatten_target_h = None;
        }
        if brush.mode == TerrainBrushMode::Flatten && brush.flatten_target_h.is_none() {
            brush.flatten_target_h = Some(lp.y);
        }

        let moved_enough = match brush.last_local_xz {
            None => true,
            Some(prev) => {
                let d = (lp.x - prev[0]).hypot(lp.z - prev[1]);
                d >= (local_r * 0.14).max(0.04)
            }
        };
        if moved_enough {
            if let Some(kind) = brush.mode.to_brush_kind(shift_held) {
                brush.last_local_xz = Some([lp.x, lp.z]);
                let coalesce = format!("terrain_stroke:{}:{}", terrain_id.0, brush.active_stroke_id);
                commands_out.push((
                    EngineCommand::TerrainBrushStroke {
                        entity: terrain_id,
                        op: TerrainBrushOp {
                            kind,
                            center_xz: [lp.x, lp.z],
                            radius: local_r,
                            strength: local_s,
                            target_height: brush.flatten_target_h,
                            biome_id: brush.biome_id,
                            flow_vec: [0.0, 0.0],
                            terrace_step: (brush.terrace_step / sy).max(0.05),
                        },
                    },
                    Some(coalesce),
                ));
            }
        }
        return true;
    }

    // Consume primary pointer press/hover while brush is active so camera orbit does not fight sculpting
    brush.stroke_in_progress
}
