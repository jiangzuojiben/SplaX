//! Declarative Gizmo Registry, Category Filtering & Draw Flags
//! (inspired by Unity's `[DrawGizmo(GizmoType)]`, `OnDrawGizmos`, and Gizmos dropdown).

use crate::gizmos::GizmoVisibility;
use crate::gizmos::drawer::GizmoDrawer;
use crate::i18n::t;
use engine_debug::{CVarRegistry, CVarValue, DebugDrawQueue};
use engine_ecs::components::EntityId;
use engine_ecs::world::GameWorld;
use glam::Mat4;
use std::collections::HashMap;

/// First-class Gizmo categories matching SplaX engine subsystems and `debug.draw.*` CVars.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GizmoCategory {
    WorldAxes = 0,
    Lights = 1,
    Cameras = 2,
    Gameplay = 3,
    Triggers = 4,
    Navigation = 5,
    Audio = 6,
    Physics = 7,
    Skeleton = 8,
    Splines = 9,
    Volumes = 10,
    UserDebugDraw = 11,
}

impl GizmoCategory {
    pub const COUNT: usize = 12;

    pub const ALL: &'static [GizmoCategory] = &[
        GizmoCategory::WorldAxes,
        GizmoCategory::Lights,
        GizmoCategory::Cameras,
        GizmoCategory::Gameplay,
        GizmoCategory::Triggers,
        GizmoCategory::Navigation,
        GizmoCategory::Audio,
        GizmoCategory::Physics,
        GizmoCategory::Skeleton,
        GizmoCategory::Splines,
        GizmoCategory::Volumes,
        GizmoCategory::UserDebugDraw,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical CLI / GM command identifier for `showGizmos <category>`.
    pub const fn key(self) -> &'static str {
        match self {
            Self::WorldAxes => "axes",
            Self::Lights => "lights",
            Self::Cameras => "cameras",
            Self::Gameplay => "gameplay",
            Self::Triggers => "triggers",
            Self::Navigation => "nav",
            Self::Audio => "audio",
            Self::Physics => "physics",
            Self::Skeleton => "skeleton",
            Self::Splines => "splines",
            Self::Volumes => "volumes",
            Self::UserDebugDraw => "debugdraw",
        }
    }

    pub const fn aliases(self) -> &'static [&'static str] {
        match self {
            Self::WorldAxes => &["world", "origin"],
            Self::Lights => &["light"],
            Self::Cameras => &["cam", "camera"],
            Self::Gameplay => &["kcc", "char", "character"],
            Self::Triggers => &["trigger", "tv"],
            Self::Navigation => &["navigation", "navmesh", "ai"],
            Self::Audio => &["sound"],
            Self::Physics => &["phys", "cloth", "mpm", "force"],
            Self::Skeleton => &["bones", "rig", "ik"],
            Self::Splines => &["spline", "curve"],
            Self::Volumes => &["volume", "sdf"],
            Self::UserDebugDraw => &["user", "debug", "draw"],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::WorldAxes => t("gizmo.cat.world_axes") /* World Axes */,
            Self::Lights => t("gizmo.cat.lights") /* Lights */,
            Self::Cameras => t("gizmo.cat.cameras") /* Cameras */,
            Self::Gameplay => t("gizmo.cat.gameplay") /* Character (KCC) */,
            Self::Triggers => t("gizmo.cat.triggers") /* Trigger Volumes */,
            Self::Navigation => t("gizmo.cat.navigation") /* Navigation */,
            Self::Audio => t("gizmo.cat.audio") /* Audio */,
            Self::Physics => t("gizmo.cat.physics") /* Cloth / MPM / Force */,
            Self::Skeleton => t("gizmo.cat.skeleton") /* Skeleton & IK */,
            Self::Splines => t("gizmo.cat.splines") /* Splines */,
            Self::Volumes => t("gizmo.cat.volumes") /* Volumes & SDF */,
            Self::UserDebugDraw => t("gizmo.cat.user_debug_draw") /* User DebugDraw */,
        }
    }

    /// Matching built-in `engine-debug` CVar name, if one exists.
    pub const fn cvar_name(self) -> Option<&'static str> {
        match self {
            Self::Gameplay => Some("debug.draw.kcc"),
            Self::Navigation => Some("debug.draw.nav"),
            Self::Triggers => Some("debug.draw.triggers"),
            Self::Audio => Some("debug.draw.audio"),
            Self::Volumes => Some("debug.draw.volumes"),
            _ => None,
        }
    }

    /// Parse a category token (canonical key or alias, case-insensitive).
    pub fn from_token(token: &str) -> Option<Self> {
        let low = token.trim().to_ascii_lowercase();
        Self::ALL.iter().copied().find(|c| {
            c.key().eq_ignore_ascii_case(&low)
                || c.aliases().iter().any(|a| a.eq_ignore_ascii_case(&low))
        })
    }
}

/// Bitmask mirroring Unity's `GizmoType` flags passed to every `GizmoProvider`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GizmoDrawFlags(u8);

impl GizmoDrawFlags {
    pub const NONE: Self = Self(0);
    /// Entity is currently selected (`OnDrawGizmosSelected`).
    pub const SELECTED: Self = Self(1 << 0);
    /// Entity is not selected (`OnDrawGizmos`).
    pub const NOT_SELECTED: Self = Self(1 << 1);
    /// Viewport is in Play mode (allows live velocity/telemetry overlays).
    pub const IN_PLAY_MODE: Self = Self(1 << 2);
    /// Viewport is in Edit mode.
    pub const IN_EDIT_MODE: Self = Self(1 << 3);
    /// Entity is effectively active in hierarchy.
    pub const ACTIVE: Self = Self(1 << 4);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    #[inline]
    pub const fn is_selected(self) -> bool {
        self.contains(Self::SELECTED)
    }

    #[inline]
    pub const fn is_play_mode(self) -> bool {
        self.contains(Self::IN_PLAY_MODE)
    }

    #[inline]
    pub const fn is_active(self) -> bool {
        self.contains(Self::ACTIVE)
    }
}

/// Per-category visibility filter & icon scale (separate instances for Edit vs Runtime/Play).
#[derive(Clone, Debug, PartialEq)]
pub struct GizmoFilter {
    enabled: [bool; GizmoCategory::COUNT],
    /// When true (Unity default), selected entities still draw their `OnDrawGizmosSelected`
    /// visualizers even if their category is toggled off.
    pub always_draw_selected: bool,
    pub icon_scale: f32,
}

impl GizmoFilter {
    /// Default Edit-mode filter: all component categories enabled, `WorldAxes` off by default.
    pub fn default_edit() -> Self {
        let mut enabled = [true; GizmoCategory::COUNT];
        enabled[GizmoCategory::WorldAxes.index()] = false;
        Self {
            enabled,
            always_draw_selected: true,
            icon_scale: 1.0,
        }
    }

    /// Default Play-mode Runtime overlay filter: all categories enabled when `showGizmos` is ON.
    pub fn default_runtime() -> Self {
        Self {
            enabled: [true; GizmoCategory::COUNT],
            always_draw_selected: true,
            icon_scale: 1.0,
        }
    }

    #[inline]
    pub fn is_enabled(&self, cat: GizmoCategory) -> bool {
        self.enabled[cat.index()]
    }

    #[inline]
    pub fn set_enabled(&mut self, cat: GizmoCategory, on: bool) {
        self.enabled[cat.index()] = on;
    }

    #[inline]
    pub fn toggle(&mut self, cat: GizmoCategory) -> bool {
        let next = !self.enabled[cat.index()];
        self.enabled[cat.index()] = next;
        next
    }

    pub fn set_all(&mut self, on: bool) {
        self.enabled = [on; GizmoCategory::COUNT];
    }

    pub fn any_enabled(&self) -> bool {
        self.enabled.iter().any(|&b| b)
    }

    pub fn enabled_count(&self) -> usize {
        self.enabled.iter().filter(|&&b| b).count()
    }

    /// Sync a category change to its corresponding `debug.draw.*` CVar if mapped.
    pub fn sync_category_to_cvar(cat: GizmoCategory, on: bool, cvars: &mut CVarRegistry) {
        if let Some(name) = cat.cvar_name() {
            let _ = cvars.set(name, CVarValue::Bool(on));
        }
    }
}

/// Read-only per-frame context passed to each registered `GizmoProvider`.
pub struct GizmoContext<'a> {
    pub world: &'a GameWorld,
    pub selected: Option<EntityId>,
    pub is_playing: bool,
    pub skip_camera_entity: Option<EntityId>,
    pub edit_preview_bones: &'a HashMap<EntityId, Vec<Mat4>>,
    pub debug_draw: Option<&'a DebugDrawQueue>,
    pub filter: &'a GizmoFilter,
    pub visibility: GizmoVisibility,
    /// Optional per-category runtime override from `debug.draw.*` CVars when master overlay is off.
    pub cvar_category_overrides: [bool; GizmoCategory::COUNT],
}

impl<'a> GizmoContext<'a> {
    #[inline]
    pub fn is_category_active(&self, category: GizmoCategory) -> bool {
        if self.cvar_category_overrides[category.index()] {
            return true;
        }
        self.visibility != GizmoVisibility::Off && self.filter.is_enabled(category)
    }

    /// Evaluate Unity-style `GizmoDrawFlags` for a specific entity in `category`.
    /// Returns `None` if this entity should be skipped under the active visibility & filter.
    pub fn entity_flags(&self, id: EntityId, category: GizmoCategory) -> Option<GizmoDrawFlags> {
        let is_sel = self.selected == Some(id);
        let cvar_forced = self.cvar_category_overrides[category.index()];
        let visible = if cvar_forced {
            true
        } else {
            match self.visibility {
                GizmoVisibility::Off => false,
                GizmoVisibility::Selected => is_sel,
                GizmoVisibility::All => {
                    self.filter.is_enabled(category)
                        || (is_sel && self.filter.always_draw_selected)
                }
            }
        };
        if !visible {
            return None;
        }
        let mut flags = if is_sel {
            GizmoDrawFlags::SELECTED
        } else {
            GizmoDrawFlags::NOT_SELECTED
        };
        flags = flags.union(if self.is_playing {
            GizmoDrawFlags::IN_PLAY_MODE
        } else {
            GizmoDrawFlags::IN_EDIT_MODE
        });
        if self.world.is_effective_active(id) {
            flags = flags.union(GizmoDrawFlags::ACTIVE);
        }
        Some(flags)
    }
}

/// Extensible visualizer unit (analogous to Unity's `[DrawGizmo]` / `OnDrawGizmos`).
pub trait GizmoProvider: Send + Sync {
    fn id(&self) -> &'static str;
    fn category(&self) -> GizmoCategory;
    fn label(&self) -> &'static str;
    fn draw(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>);
}

/// Ordered registry of built-in and custom `GizmoProvider` visualizers.
pub struct GizmoRegistry {
    providers: Vec<Box<dyn GizmoProvider>>,
}

impl Default for GizmoRegistry {
    fn default() -> Self {
        Self::with_builtin_providers()
    }
}

impl GizmoRegistry {
    pub fn new() -> Self {
        Self {
            providers: Vec::new(),
        }
    }

    pub fn with_builtin_providers() -> Self {
        let mut reg = Self::new();
        crate::gizmos::builtin::register_builtin_providers(&mut reg);
        reg
    }

    /// Register a new `GizmoProvider` (replaces any existing provider with the same `id`).
    pub fn register(&mut self, provider: Box<dyn GizmoProvider>) {
        let id = provider.id();
        if let Some(slot) = self.providers.iter_mut().find(|p| p.id() == id) {
            *slot = provider;
        } else {
            self.providers.push(provider);
        }
    }

    /// Remove a registered provider by `id`. Returns true if removed.
    pub fn unregister(&mut self, id: &str) -> bool {
        let before = self.providers.len();
        self.providers.retain(|p| p.id() != id);
        self.providers.len() != before
    }

    pub fn providers(&self) -> &[Box<dyn GizmoProvider>] {
        &self.providers
    }

    pub fn len(&self) -> usize {
        self.providers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }

    /// Execute all active providers in registration order.
    pub fn draw_all(&self, ctx: &GizmoContext<'_>, g: &mut GizmoDrawer<'_>) {
        for p in &self.providers {
            let cat = p.category();
            let cvar_forced = ctx.cvar_category_overrides[cat.index()];
            let may_draw_any = cvar_forced
                || (ctx.visibility != GizmoVisibility::Off
                    && (ctx.filter.is_enabled(cat)
                        || (ctx.selected.is_some() && ctx.filter.always_draw_selected)));
            if !may_draw_any {
                continue;
            }
            p.draw(ctx, g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyProvider(&'static str, GizmoCategory);
    impl GizmoProvider for DummyProvider {
        fn id(&self) -> &'static str {
            self.0
        }
        fn category(&self) -> GizmoCategory {
            self.1
        }
        fn label(&self) -> &'static str {
            self.0
        }
        fn draw(&self, _ctx: &GizmoContext<'_>, _g: &mut GizmoDrawer<'_>) {}
    }

    #[test]
    fn category_token_parsing_and_registry_crud() {
        assert_eq!(GizmoCategory::from_token("kcc"), Some(GizmoCategory::Gameplay));
        assert_eq!(GizmoCategory::from_token("TRIGGERS"), Some(GizmoCategory::Triggers));
        assert_eq!(GizmoCategory::from_token("nav"), Some(GizmoCategory::Navigation));
        assert_eq!(GizmoCategory::from_token("debugdraw"), Some(GizmoCategory::UserDebugDraw));
        assert_eq!(GizmoCategory::from_token("unknown_cat"), None);

        let mut reg = GizmoRegistry::new();
        reg.register(Box::new(DummyProvider("custom.a", GizmoCategory::Gameplay)));
        reg.register(Box::new(DummyProvider("custom.b", GizmoCategory::Triggers)));
        assert_eq!(reg.len(), 2);
        // Duplicate ID replaces in place
        reg.register(Box::new(DummyProvider("custom.a", GizmoCategory::Audio)));
        assert_eq!(reg.len(), 2);
        assert_eq!(reg.providers()[0].category(), GizmoCategory::Audio);
        assert!(reg.unregister("custom.a"));
        assert!(!reg.unregister("custom.a"));
        assert_eq!(reg.len(), 1);
    }

    #[test]
    fn filter_and_cvar_sync_behave_cleanly() {
        let mut f = GizmoFilter::default_runtime();
        assert!(f.is_enabled(GizmoCategory::Triggers));
        assert!(!f.toggle(GizmoCategory::Triggers));
        assert!(!f.is_enabled(GizmoCategory::Triggers));

        let mut cvars = CVarRegistry::with_builtin_engine_cvars();
        GizmoFilter::sync_category_to_cvar(GizmoCategory::Triggers, true, &mut cvars);
        assert!(cvars.get_bool("debug.draw.triggers", false));
        GizmoFilter::sync_category_to_cvar(GizmoCategory::Triggers, false, &mut cvars);
        assert!(!cvars.get_bool("debug.draw.triggers", true));
    }
}
