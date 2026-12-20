//! Unity-inspired 3D Gizmos & Handles Framework for SplaX Studio.
//!
//! Architecture:
//! - [`drawer::GizmoDrawer`]: stateful immediate-mode 3D drawer (`color`, `matrix`, `thickness`,
//!   near-plane clipped projection, wireframe/translucent/frustum/capsule/label primitives).
//! - [`registry::GizmoRegistry`] & [`registry::GizmoProvider`]: extensible component & runtime
//!   visualizer registry with [`registry::GizmoCategory`] filtering and [`registry::GizmoDrawFlags`].
//! - [`builtin`]: all SplaX core component visualizers + `WorldAxes` + `DebugDrawQueue`.
//! - [`handles`]: Edit-mode interactive W/E/R Transform & Spline manipulation handles.

pub mod builtin;
pub mod drawer;
pub mod handles;
pub mod registry;

pub use builtin::entity_world_pos;
pub use drawer::GizmoDrawer;
pub use handles::{
    GizmoDragState, GizmoFrameResult, GizmoHandle, GizmoMode, GizmoSnapSettings, GizmoSpace,
};
pub use registry::{
    GizmoCategory, GizmoContext, GizmoDrawFlags, GizmoFilter, GizmoProvider, GizmoRegistry,
};

use crate::i18n::{t, tf};
use crate::theme;
use engine_command::command::EngineCommand;
use engine_core::camera::OrbitCamera;
use engine_debug::{CVarRegistry, CVarValue, DebugDrawQueue};
use engine_ecs::components::EntityId;
use engine_ecs::world::GameWorld;
use glam::{Mat4, Vec3};
use std::collections::HashMap;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum GizmoVisibility {
    Off,
    Selected,
    #[default]
    All,
}

impl GizmoVisibility {
    pub fn label(self) -> &'static str {
        match self {
            GizmoVisibility::Off => t("gizmo.visibility.off") /* Gizmos: Off */,
            GizmoVisibility::Selected => t("gizmo.visibility.selected") /* Gizmos: Selected */,
            GizmoVisibility::All => t("gizmo.visibility.all") /* Gizmos: All */,
        }
    }

    pub fn next(self) -> Self {
        match self {
            GizmoVisibility::Off => GizmoVisibility::Selected,
            GizmoVisibility::Selected => GizmoVisibility::All,
            GizmoVisibility::All => GizmoVisibility::Off,
        }
    }
}

/// Unified Studio Gizmo & Handle coordinator with independent Edit-mode and Play-mode states.
pub struct GizmoSystem {
    /// Edit-mode component gizmo visibility (`Off / Selected / All`).
    pub visibility: GizmoVisibility,
    pub mode: GizmoMode,
    pub space: GizmoSpace,
    pub snap: GizmoSnapSettings,
    pub drag: Option<GizmoDragState>,
    /// Active 3D Spline control-point drag: `(entity_id, point_index, plane_normal_world, entity_inv)`.
    pub spline_drag: Option<(EntityId, usize, Vec3, Mat4)>,
    /// Extensible provider registry (built-ins + custom providers).
    pub registry: GizmoRegistry,
    /// Edit-mode per-category filter.
    pub edit_filter: GizmoFilter,
    /// Play-mode master runtime 3D Gizmo overlay toggle (controlled by GM `showGizmos` or Gizmos dropdown).
    pub runtime_enabled: bool,
    /// Play-mode per-category filter (isolated from Edit-mode settings).
    pub runtime_filter: GizmoFilter,
    /// Tracks which `debug.draw.<cat>` CVars were explicitly mutated in Play mode so Play->Edit resets cleanly.
    runtime_touched_cvars: [bool; GizmoCategory::COUNT],
}

impl Default for GizmoSystem {
    fn default() -> Self {
        Self {
            visibility: GizmoVisibility::All,
            mode: GizmoMode::Translate,
            space: GizmoSpace::World,
            snap: GizmoSnapSettings::default(),
            drag: None,
            spline_drag: None,
            registry: GizmoRegistry::with_builtin_providers(),
            edit_filter: GizmoFilter::default_edit(),
            runtime_enabled: false,
            runtime_filter: GizmoFilter::default_runtime(),
            runtime_touched_cvars: [false; GizmoCategory::COUNT],
        }
    }
}

impl GizmoSystem {
    /// Register an additional custom `GizmoProvider` (replaces existing provider with the same `id`).
    pub fn register_provider(&mut self, provider: Box<dyn GizmoProvider>) {
        self.registry.register(provider);
    }

    /// Cleanly reset all Play-mode runtime gizmo overrides and active drags when exiting Play -> Edit.
    pub fn on_exit_play(&mut self, cvars: &mut CVarRegistry) {
        self.runtime_enabled = false;
        self.runtime_filter = GizmoFilter::default_runtime();
        self.drag = None;
        self.spline_drag = None;
        for &cat in GizmoCategory::ALL {
            if self.runtime_touched_cvars[cat.index()] {
                if let Some(cvar) = cat.cvar_name() {
                    let _ = cvars.set(cvar, CVarValue::Bool(false));
                }
                self.runtime_touched_cvars[cat.index()] = false;
            }
        }
    }

    /// Set a Play-mode category toggle and mirror it into its `debug.draw.*` CVar if mapped.
    pub fn set_runtime_category(
        &mut self,
        cat: GizmoCategory,
        on: bool,
        cvars: &mut CVarRegistry,
    ) {
        self.runtime_filter.set_enabled(cat, on);
        if cat.cvar_name().is_some() {
            GizmoFilter::sync_category_to_cvar(cat, on, cvars);
            self.runtime_touched_cvars[cat.index()] = true;
        }
    }

    /// Compute active `debug.draw.<cat>` CVar overrides for Play mode.
    fn runtime_cvar_overrides(cvars: &CVarRegistry) -> [bool; GizmoCategory::COUNT] {
        let mut out = [false; GizmoCategory::COUNT];
        for &cat in GizmoCategory::ALL {
            if let Some(name) = cat.cvar_name() {
                out[cat.index()] = cvars.get_bool(name, false);
            }
        }
        out
    }

    /// Draw Edit-mode 3D->2D projected component visualizers and interactive W/E/R & Spline handles.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_and_interact(
        &mut self,
        ui: &mut egui::Ui,
        viewport_rect: egui::Rect,
        camera: &OrbitCamera,
        virt_size: (u32, u32),
        world: &GameWorld,
        selected: Option<EntityId>,
        allow_translate_drag: bool,
        skip_camera_entity: Option<EntityId>,
        edit_preview_bones: &HashMap<EntityId, Vec<Mat4>>,
        commands_out: &mut Vec<(EngineCommand, Option<String>)>,
    ) -> GizmoFrameResult {
        if self.visibility == GizmoVisibility::Off {
            self.drag = None;
            self.spline_drag = None;
            return GizmoFrameResult {
                consumed_pointer: false,
            };
        }

        // 1. Read-only component visualizers via extensible GizmoRegistry
        let ctx = GizmoContext {
            world,
            selected,
            is_playing: false,
            skip_camera_entity,
            edit_preview_bones,
            debug_draw: None,
            filter: &self.edit_filter,
            visibility: self.visibility,
            cvar_category_overrides: [false; GizmoCategory::COUNT],
        };
        let mut drawer = GizmoDrawer::new(
            ui,
            viewport_rect,
            camera,
            virt_size,
            self.edit_filter.icon_scale,
        );
        self.registry.draw_all(&ctx, &mut drawer);

        // 2. Interactive W/E/R Transform & Spline manipulation handles
        handles::interact_and_draw_handles(
            self.mode,
            self.space,
            &self.snap,
            &mut self.drag,
            &mut self.spline_drag,
            ui,
            viewport_rect,
            camera,
            virt_size,
            world,
            selected,
            allow_translate_drag,
            commands_out,
        )
    }

    /// Draw Play-mode runtime 3D Gizmo overlay (`showGizmos`, `debug.draw.*` CVars, and `DebugDrawQueue`).
    ///
    /// Performs an O(1) early exit with zero ECS scans when no runtime gizmos or debug primitives are active.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_runtime_overlay(
        &self,
        ui: &mut egui::Ui,
        viewport_rect: egui::Rect,
        camera: &OrbitCamera,
        virt_size: (u32, u32),
        world: &GameWorld,
        selected: Option<EntityId>,
        skip_camera_entity: Option<EntityId>,
        debug_draw: &DebugDrawQueue,
        cvars: &CVarRegistry,
    ) {
        if !viewport_rect.is_positive() {
            return;
        }
        let cvar_overrides = Self::runtime_cvar_overrides(cvars);
        let any_cvar_cat = cvar_overrides.iter().any(|&b| b);
        let has_debug_draw = debug_draw.enabled
            && !debug_draw.is_empty()
            && self.runtime_filter.is_enabled(GizmoCategory::UserDebugDraw);

        if !self.runtime_enabled && !any_cvar_cat && !has_debug_draw {
            return;
        }

        let mut overrides = cvar_overrides;
        if has_debug_draw {
            overrides[GizmoCategory::UserDebugDraw.index()] = true;
        }

        let empty_bones = HashMap::new();
        let ctx = GizmoContext {
            world,
            selected,
            is_playing: true,
            skip_camera_entity,
            edit_preview_bones: &empty_bones,
            debug_draw: Some(debug_draw),
            filter: &self.runtime_filter,
            visibility: if self.runtime_enabled {
                GizmoVisibility::All
            } else {
                GizmoVisibility::Off
            },
            cvar_category_overrides: overrides,
        };

        let mut drawer = GizmoDrawer::new(
            ui,
            viewport_rect,
            camera,
            virt_size,
            self.runtime_filter.icon_scale,
        );
        self.registry.draw_all(&ctx, &mut drawer);

        // Compact top-right runtime status pill when `showGizmos` or a `debug.draw.*` category is active
        if self.runtime_enabled || any_cvar_cat {
            let badge_text = if self.runtime_enabled {
                tf(
                    "gizmo.runtime_badge_on",
                    &[
                        ("enabled", &self.runtime_filter.enabled_count()),
                        ("total", &GizmoCategory::COUNT),
                    ],
                ) /* GM: showGizmos [ON] ({enabled}/{total})  (~) */
            } else {
                let active_cats: Vec<&str> = GizmoCategory::ALL
                    .iter()
                    .copied()
                    .filter(|c| cvar_overrides[c.index()])
                    .map(GizmoCategory::label)
                    .collect();
                tf("gizmo.runtime_badge_cats", &[("cats", &active_cats.join(", "))]) /* Gizmos: {cats}  (~) */
            };
            let painter = drawer.painter();
            let galley = painter.layout_no_wrap(
                badge_text,
                egui::FontId::monospace(11.0),
                egui::Color32::from_rgb(228, 242, 255),
            );
            let pad = egui::vec2(8.0, 4.0);
            let size = galley.size() + pad * 2.0;
            let rect = egui::Rect::from_min_size(
                egui::pos2(viewport_rect.max.x - size.x - 10.0, viewport_rect.min.y + 10.0),
                size,
            );
            painter.rect_filled(
                rect,
                4.0,
                egui::Color32::from_rgba_unmultiplied(12, 16, 26, 200),
            );
            painter.rect_stroke(
                rect,
                4.0,
                egui::Stroke::new(1.0, theme::PLAY_GREEN),
                egui::StrokeKind::Inside,
            );
            painter.galley(rect.min + pad, galley, egui::Color32::WHITE);
        }
    }

    /// Render the Studio-only 3D Debug Draw queue (`engine_debug::DebugDrawQueue`) in Edit mode.
    pub fn draw_debug_draw_queue(
        &self,
        ui: &mut egui::Ui,
        viewport_rect: egui::Rect,
        camera: &OrbitCamera,
        virt_size: (u32, u32),
        queue: &DebugDrawQueue,
    ) {
        if !queue.enabled
            || queue.is_empty()
            || !self.edit_filter.is_enabled(GizmoCategory::UserDebugDraw)
        {
            return;
        }
        let mut drawer = GizmoDrawer::new(
            ui,
            viewport_rect,
            camera,
            virt_size,
            self.edit_filter.icon_scale,
        );
        builtin::draw_debug_draw_queue_with_drawer(&mut drawer, queue);
    }

    /// Unity-style compact `Gizmos ▾` dropdown button for the Viewport toolbar.
    /// Automatically switches between Edit-mode and Play-mode filters without cross-pollution.
    pub fn draw_gizmos_dropdown_ui(
        &mut self,
        ui: &mut egui::Ui,
        is_playing: bool,
        saved_gizmo_visibility: &mut Option<GizmoVisibility>,
        cvars: &mut CVarRegistry,
    ) {
        let btn_label = if is_playing {
            if self.runtime_enabled {
                t("gizmo.dropdown.play_on") /* Gizmos: Play ON ▾ */
            } else {
                t("gizmo.dropdown.play_off") /* Gizmos: Play OFF ▾ */
            }
        } else {
            match self.visibility {
                GizmoVisibility::Off => t("gizmo.dropdown.off") /* Gizmos: Off ▾ */,
                GizmoVisibility::Selected => t("gizmo.dropdown.sel") /* Gizmos: Sel ▾ */,
                GizmoVisibility::All => t("gizmo.dropdown.all") /* Gizmos: All ▾ */,
            }
        };

        ui.menu_button(btn_label, |ui| {
            ui.set_min_width(210.0);
            if is_playing {
                ui.label(
                    egui::RichText::new(t("gizmo.dropdown.runtime_header") /* Runtime Gizmos (Play Mode) */)
                        .strong()
                        .size(11.5)
                        .color(theme::PLAY_GREEN),
                );
                ui.checkbox(
                    &mut self.runtime_enabled,
                    t("gizmo.dropdown.show_runtime") /* Show Runtime Gizmos (showGizmos) */,
                );
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.small_button(t("common.all") /* All */).clicked() {
                        self.runtime_filter.set_all(true);
                    }
                    if ui.small_button(t("common.none") /* None */).clicked() {
                        self.runtime_filter.set_all(false);
                    }
                });
                ui.add(
                    egui::Slider::new(&mut self.runtime_filter.icon_scale, 0.5..=2.0)
                        .text(t("gizmo.dropdown.icon_scale") /* Icon Scale */),
                );
                ui.separator();
                for &cat in GizmoCategory::ALL {
                    let mut on = self.runtime_filter.is_enabled(cat);
                    if ui.checkbox(&mut on, cat.label()).changed() {
                        self.set_runtime_category(cat, on, cvars);
                    }
                }
            } else {
                ui.label(
                    egui::RichText::new(t("gizmo.dropdown.scene_header") /* Scene Gizmos (Edit Mode) */)
                        .strong()
                        .size(11.5)
                        .color(theme::ACCENT_BLUE),
                );
                ui.horizontal(|ui| {
                    for (vis, lbl) in [
                        (GizmoVisibility::All, t("common.all") /* All */),
                        (GizmoVisibility::Selected, t("gizmo.dropdown.selected") /* Selected */),
                        (GizmoVisibility::Off, t("common.off") /* Off */),
                    ] {
                        if ui.selectable_label(self.visibility == vis, lbl).clicked() {
                            *saved_gizmo_visibility = None;
                            self.visibility = vis;
                        }
                    }
                });
                ui.checkbox(
                    &mut self.edit_filter.always_draw_selected,
                    t("gizmo.dropdown.always_draw_selected") /* Always Draw Selected */,
                );
                ui.add(
                    egui::Slider::new(&mut self.edit_filter.icon_scale, 0.5..=2.0)
                        .text(t("gizmo.dropdown.icon_scale") /* Icon Scale */),
                );
                ui.separator();
                ui.horizontal(|ui| {
                    if ui.small_button(t("common.all") /* All */).clicked() {
                        self.edit_filter.set_all(true);
                    }
                    if ui.small_button(t("common.none") /* None */).clicked() {
                        self.edit_filter.set_all(false);
                    }
                });
                for &cat in GizmoCategory::ALL {
                    let mut on = self.edit_filter.is_enabled(cat);
                    if ui.checkbox(&mut on, cat.label()).changed() {
                        self.edit_filter.set_enabled(cat, on);
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn play_exit_resets_runtime_gizmos_without_mutating_edit_visibility() {
        let mut sys = GizmoSystem::default();
        let mut cvars = CVarRegistry::with_builtin_engine_cvars();

        sys.visibility = GizmoVisibility::Selected;
        sys.edit_filter.set_enabled(GizmoCategory::Lights, false);

        // Toggle runtime gizmos during Play
        sys.runtime_enabled = true;
        sys.set_runtime_category(GizmoCategory::Triggers, true, &mut cvars);
        assert!(cvars.get_bool("debug.draw.triggers", false));

        // Exit Play -> Edit
        sys.on_exit_play(&mut cvars);
        assert!(!sys.runtime_enabled);
        assert!(!cvars.get_bool("debug.draw.triggers", true));
        // Edit state completely untouched
        assert_eq!(sys.visibility, GizmoVisibility::Selected);
        assert!(!sys.edit_filter.is_enabled(GizmoCategory::Lights));
    }
}
