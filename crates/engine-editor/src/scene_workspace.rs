//! Multi-scene workspace manager for SplaX Studio.
//!
//! Manages open scene slots (`OpenSceneSlot`), lossless in-memory snapshots (`GameWorld` +
//! `RenderSettings` + `OrbitCamera` + palette/resolution state), per-scene isolated `CommandBus`
//! undo/redo stacks, dirty tracking, and Play -> Edit rollback guarantees before scene switching.

use crate::scene_list::scanner::SceneIndexEntry;
use engine_command::bus::{CommandBus, EngineState};
use engine_core::dirty::DirtyFlags;
use engine_core::palette::PalettePreset;
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_runtime::host::EngineHost;
use engine_scene::scene_doc::SceneDoc;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Lossless in-memory snapshot of an open scene kept alive while parked in the background.
#[derive(Clone, Debug)]
pub struct SceneWorkspaceSnapshot {
    pub doc: SceneDoc,
    pub selected_palette: usize,
    pub bake_resolution: f32,
    pub palettes: Vec<PalettePreset>,
}

impl SceneWorkspaceSnapshot {
    /// Capture the full editable state (world, render settings, editor camera, palettes, resolution).
    pub fn capture(state: &EngineState) -> Self {
        let doc = SceneDoc::from_world_with_settings(
            &state.world,
            Some(state.settings.clone()),
            Some(state.camera.clone()),
        );
        Self {
            doc,
            selected_palette: state.selected_palette,
            bake_resolution: state.bake_resolution,
            palettes: state.palettes.clone(),
        }
    }

    /// Restore this snapshot directly onto `EngineState` without pushing a cross-scene command
    /// onto `CommandBus`.
    pub fn apply_to_state(&self, state: &mut EngineState) {
        let mut world = self.doc.to_world();
        world.rebuild_children_and_transforms();
        state.world = world;
        if let Some(ref settings) = self.doc.render_settings {
            state.settings = settings.clone();
        } else {
            state.settings.background_srgb = self.doc.meta.background;
        }
        if let Some(ref cam) = self.doc.editor_camera {
            state.camera = cam.clone();
        }
        state.bake_resolution = self.bake_resolution;
        if !self.palettes.is_empty() {
            state.palettes = self.palettes.clone();
            state.selected_palette = self
                .selected_palette
                .min(state.palettes.len().saturating_sub(1));
        } else {
            state.selected_palette = self
                .selected_palette
                .min(state.palettes.len().saturating_sub(1));
        }
        state.baked_world_stale = true;
    }
}

/// Outcome of a scene save attempt, used to guard pending transitions against cancel/failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaveOutcome {
    Saved(PathBuf),
    Cancelled,
    Failed(String),
}

impl SaveOutcome {
    pub fn is_saved(&self) -> bool {
        matches!(self, Self::Saved(_))
    }
}

/// Full in-memory record for one currently open scene in SplaX Studio's multi-scene workspace.
pub struct OpenSceneSlot {
    pub id: u64,
    pub name: String,
    pub path: Option<PathBuf>,
    pub uri: String,
    pub preset_id: Option<String>,
    pub dirty: bool,
    pub entity_count: usize,
    /// Preserved editable snapshot while this scene is parked in the background (`None` while active).
    pub snapshot: Option<SceneWorkspaceSnapshot>,
    /// Per-scene isolated Undo/Redo `CommandBus` (`None` while active because `host.bus` holds it).
    pub bus: Option<CommandBus>,
    /// Latest mutating command log ID recorded at last save/load for dirty detection.
    saved_revision: u64,
    /// True when the scene was saved/loaded at an empty undo stack (enables clean undo-to-origin).
    clean_at_empty_undo: bool,
    /// True for newly created unsaved scenes before their first disk save.
    base_dirty: bool,
}

/// Lightweight read-only summary of an open scene shared with Outliner & Scene List panels.
#[derive(Clone, Debug)]
pub struct OpenSceneSummary {
    pub id: u64,
    pub name: String,
    pub path: Option<PathBuf>,
    pub uri: String,
    pub preset_id: Option<String>,
    pub is_active: bool,
    pub dirty: bool,
    pub entity_count: usize,
}

impl OpenSceneSummary {
    /// True if this open scene slot corresponds to `entry` in the Scene List index.
    pub fn matches_entry(&self, entry: &SceneIndexEntry) -> bool {
        if let (Some(ap), Some(ep)) = (self.path.as_deref(), entry.abs_path.as_deref()) {
            if normalize_key(&ap.to_string_lossy()) == normalize_key(&ep.to_string_lossy()) {
                return true;
            }
        }
        if !self.uri.is_empty() && !entry.res_uri.is_empty() {
            if normalize_key(&self.uri) == normalize_key(&entry.res_uri) {
                return true;
            }
        }
        if let (Some(sp), Some(ep)) = (self.preset_id.as_deref(), entry.preset_id) {
            if sp.eq_ignore_ascii_case(ep) {
                return true;
            }
        }
        false
    }

    /// Compact display path (relative to `project_root` if available, else URI or unsaved label).
    pub fn display_subtitle(&self, project_root: Option<&Path>) -> String {
        if let Some(p) = self.path.as_deref() {
            project_root
                .and_then(|r| p.strip_prefix(r).ok())
                .map(|r| r.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|| p.display().to_string())
        } else if !self.uri.is_empty() {
            self.uri.clone()
        } else {
            "Unsaved Scene".to_string()
        }
    }
}

/// Latest mutating command ID on `CommandBus`.
///
/// Ignores non-document commands such as Play/Pause/Stop, FrameCamera, and Checkpoints so
/// entering Play mode or framing the viewport never marks a scene dirty.
/// Once REQ-02 (`CommandBus::document_revision()`) is merged, this helper can delegate to it directly.
pub fn bus_document_revision(bus: &CommandBus) -> u64 {
    bus.recent_log()
        .iter()
        .rev()
        .find(|entry| {
            entry.undoable
                || entry.label.starts_with("Undo")
                || entry.label.starts_with("Redo")
                || entry.label.starts_with("Rollback")
        })
        .map(|entry| entry.id)
        .unwrap_or(0)
}

/// Create a fresh `CommandBus` configured with Studio's built-in sample preset loader.
pub fn new_studio_command_bus() -> CommandBus {
    CommandBus::new().with_preset_loader(Arc::new(engine_samples::builtin_world_by_name))
}

/// Resolve a `res://...` URI to an absolute path inside `project_root` if applicable.
pub fn resolve_res_uri_to_path(project_root: Option<&Path>, uri: &str) -> Option<PathBuf> {
    let rel = uri.strip_prefix("res://")?;
    project_root.map(|r| r.join(rel))
}

/// Derive a `res://...` URI for `path` if it sits inside `project_root`.
pub fn path_to_res_uri(project_root: Option<&Path>, path: &Path) -> String {
    if let Some(root) = project_root {
        if let Ok(rel) = path.strip_prefix(root) {
            return format!("res://{}", rel.to_string_lossy().replace('\\', "/"));
        }
    }
    String::new()
}

fn normalize_key(raw: &str) -> String {
    raw.replace('\\', "/").to_ascii_lowercase()
}

/// State machine owning all open scene slots and multi-scene transitions.
pub struct SceneWorkspaceManager {
    pub open_scenes: Vec<OpenSceneSlot>,
    pub active_scene_idx: usize,
    next_open_scene_id: u64,
    pub scene_closed: bool,
}

impl Default for SceneWorkspaceManager {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneWorkspaceManager {
    pub fn new() -> Self {
        Self {
            open_scenes: Vec::new(),
            active_scene_idx: 0,
            next_open_scene_id: 1,
            scene_closed: false,
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = self.next_open_scene_id;
        self.next_open_scene_id = self.next_open_scene_id.saturating_add(1).max(1);
        id
    }

    pub fn is_scene_closed(&self) -> bool {
        self.scene_closed
    }

    pub fn active_slot(&self) -> Option<&OpenSceneSlot> {
        if self.scene_closed {
            None
        } else {
            self.open_scenes.get(self.active_scene_idx)
        }
    }

    pub fn active_slot_mut(&mut self) -> Option<&mut OpenSceneSlot> {
        if self.scene_closed {
            None
        } else {
            self.open_scenes.get_mut(self.active_scene_idx)
        }
    }

    pub fn slot_by_id(&self, id: u64) -> Option<&OpenSceneSlot> {
        self.open_scenes.iter().find(|s| s.id == id)
    }

    pub fn find_by_id(&self, id: u64) -> Option<usize> {
        self.open_scenes.iter().position(|s| s.id == id)
    }

    pub fn find_by_path(&self, path: &Path) -> Option<usize> {
        let needle = normalize_key(&path.to_string_lossy());
        self.open_scenes.iter().position(|s| {
            s.path
                .as_deref()
                .map(|p| normalize_key(&p.to_string_lossy()) == needle)
                .unwrap_or(false)
        })
    }

    pub fn find_by_uri(&self, uri: &str) -> Option<usize> {
        if uri.is_empty() {
            return None;
        }
        let needle = normalize_key(uri);
        self.open_scenes
            .iter()
            .position(|s| !s.uri.is_empty() && normalize_key(&s.uri) == needle)
    }

    pub fn find_by_preset(&self, preset_id: &str) -> Option<usize> {
        let expected_uri = format!("preset://{preset_id}");
        self.open_scenes.iter().position(|s| {
            s.preset_id
                .as_deref()
                .map(|p| p.eq_ignore_ascii_case(preset_id))
                .unwrap_or(false)
                || s.uri.eq_ignore_ascii_case(&expected_uri)
        })
    }

    /// Evaluate whether the active slot currently has unsaved changes.
    pub fn is_active_dirty(&self, bus: &CommandBus) -> bool {
        if self.scene_closed {
            return false;
        }
        let Some(slot) = self.open_scenes.get(self.active_scene_idx) else {
            return false;
        };
        compute_slot_dirty(slot, bus)
    }

    /// Ensure the currently loaded scene in `EngineHost` is represented in `open_scenes`.
    pub fn ensure_active_tracked(
        &mut self,
        host: &EngineHost,
        display_name_override: Option<&str>,
    ) {
        if self.scene_closed {
            return;
        }
        if self.open_scenes.is_empty() {
            let id = self.alloc_id();
            let path = host.reloader.path.clone().or_else(|| {
                resolve_res_uri_to_path(
                    host.project.vfs.project_root(),
                    &host.current_scene_uri,
                )
            });
            let preset_id = host
                .current_scene_uri
                .strip_prefix("preset://")
                .map(|s| s.to_string());
            let name = display_name_override
                .map(|s| s.to_string())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| {
                    let meta_name = host.state.world.meta.name.trim();
                    if meta_name.is_empty() {
                        "Untitled".to_string()
                    } else {
                        meta_name.to_string()
                    }
                });
            let rev = bus_document_revision(&host.bus);
            self.open_scenes.push(OpenSceneSlot {
                id,
                name,
                path,
                uri: host.current_scene_uri.clone(),
                preset_id,
                dirty: false,
                entity_count: host.state.world.entity_count(),
                snapshot: None,
                bus: None,
                saved_revision: rev,
                clean_at_empty_undo: !host.bus.can_undo(),
                base_dirty: false,
            });
            self.active_scene_idx = 0;
        } else {
            self.sync_active_metadata(host, display_name_override);
        }
    }

    /// Keep the active slot's entity count, dirty flag, and optional display-name override fresh.
    pub fn sync_active_metadata(
        &mut self,
        host: &EngineHost,
        display_name_override: Option<&str>,
    ) {
        if self.scene_closed {
            return;
        }
        let Some(slot) = self.open_scenes.get_mut(self.active_scene_idx) else {
            return;
        };
        slot.entity_count = host.state.world.entity_count();
        slot.dirty = compute_slot_dirty(slot, &host.bus);
        if let Some(ov) = display_name_override.filter(|s| !s.trim().is_empty()) {
            slot.name = ov.to_string();
        }
    }

    /// Build lightweight read-only summaries of all open scenes for Outliner & Scene List rendering.
    pub fn open_summaries(&self, host: &EngineHost) -> Vec<OpenSceneSummary> {
        if self.scene_closed {
            return Vec::new();
        }
        let active_dirty = self.is_active_dirty(&host.bus);
        let active_count = host.state.world.entity_count();
        self.open_scenes
            .iter()
            .enumerate()
            .map(|(idx, slot)| {
                let is_active = idx == self.active_scene_idx;
                OpenSceneSummary {
                    id: slot.id,
                    name: slot.name.clone(),
                    path: slot.path.clone(),
                    uri: slot.uri.clone(),
                    preset_id: slot.preset_id.clone(),
                    is_active,
                    dirty: if is_active { active_dirty } else { slot.dirty },
                    entity_count: if is_active {
                        active_count
                    } else {
                        slot.entity_count
                    },
                }
            })
            .collect()
    }

    /// Mark the active slot as cleanly saved at its current revision.
    pub fn mark_active_saved(
        &mut self,
        bus: &CommandBus,
        path: Option<PathBuf>,
        uri: Option<String>,
        name: Option<String>,
    ) {
        let Some(slot) = self.open_scenes.get_mut(self.active_scene_idx) else {
            return;
        };
        if let Some(p) = path {
            slot.path = Some(p);
        }
        if let Some(u) = uri {
            slot.uri = u;
        }
        if let Some(n) = name.filter(|s| !s.trim().is_empty()) {
            slot.name = n;
        }
        slot.preset_id = None;
        slot.dirty = false;
        slot.base_dirty = false;
        slot.saved_revision = bus_document_revision(bus);
        slot.clean_at_empty_undo = !bus.can_undo();
    }

    /// Mark a background (or active) slot as saved to `path`.
    pub fn mark_slot_saved(
        &mut self,
        slot_id: u64,
        host_bus: &CommandBus,
        path: PathBuf,
        uri: String,
        name: String,
    ) {
        let Some(idx) = self.find_by_id(slot_id) else {
            return;
        };
        let is_active = !self.scene_closed && idx == self.active_scene_idx;
        let slot = &mut self.open_scenes[idx];
        slot.path = Some(path);
        slot.uri = uri;
        if !name.trim().is_empty() {
            slot.name = name;
        }
        slot.preset_id = None;
        slot.dirty = false;
        slot.base_dirty = false;
        if is_active {
            slot.saved_revision = bus_document_revision(host_bus);
            slot.clean_at_empty_undo = !host_bus.can_undo();
        } else if let Some(ref b) = slot.bus {
            slot.saved_revision = bus_document_revision(b);
            slot.clean_at_empty_undo = !b.can_undo();
        }
    }

    /// Park the currently active scene into its slot (capturing full `SceneWorkspaceSnapshot`
    /// and swapping out its isolated `CommandBus`) before loading another scene in multi-open mode.
    pub fn park_active_scene_cpu(&mut self, state: &EngineState, bus: &mut CommandBus) {
        if self.scene_closed {
            return;
        }
        let Some(slot) = self.open_scenes.get_mut(self.active_scene_idx) else {
            return;
        };
        slot.dirty = compute_slot_dirty(slot, bus);
        slot.entity_count = state.world.entity_count();
        slot.snapshot = Some(SceneWorkspaceSnapshot::capture(state));
        let parked_bus = std::mem::replace(bus, new_studio_command_bus());
        slot.bus = Some(parked_bus);
    }

    /// Restore a previously parked active slot if loading a new scene failed mid-flight.
    pub fn unpark_active_scene_cpu(&mut self, state: &mut EngineState, bus: &mut CommandBus) {
        if self.scene_closed {
            return;
        }
        let Some(slot) = self.open_scenes.get_mut(self.active_scene_idx) else {
            return;
        };
        if let Some(snap) = slot.snapshot.take() {
            snap.apply_to_state(state);
        }
        if let Some(parked_bus) = slot.bus.take() {
            *bus = parked_bus;
        }
    }

    /// Register a newly loaded/created scene (already installed into `state`) as the active slot.
    ///
    /// When `replace == false` and another scene is currently open, the previous active scene must
    /// have already been parked via `park_active_scene_cpu` (or `register_new_active_scene_cpu`
    /// handles parking automatically if `previous_snapshot` is passed).
    #[allow(clippy::too_many_arguments)]
    pub fn register_loaded_active_slot(
        &mut self,
        state: &EngineState,
        bus: &mut CommandBus,
        name: String,
        path: Option<PathBuf>,
        uri: String,
        preset_id: Option<String>,
        base_dirty: bool,
        replace: bool,
    ) -> u64 {
        // Fresh isolated Undo/Redo bus for the newly loaded/created scene
        *bus = new_studio_command_bus();
        let rev = bus_document_revision(bus);
        let new_slot = OpenSceneSlot {
            id: self.alloc_id(),
            name,
            path,
            uri,
            preset_id,
            dirty: base_dirty,
            entity_count: state.world.entity_count(),
            snapshot: None,
            bus: None,
            saved_revision: rev,
            clean_at_empty_undo: !bus.can_undo(),
            base_dirty,
        };
        let new_id = new_slot.id;
        if self.scene_closed || self.open_scenes.is_empty() {
            self.open_scenes.clear();
            self.open_scenes.push(new_slot);
            self.active_scene_idx = 0;
        } else if replace && self.active_scene_idx < self.open_scenes.len() {
            self.open_scenes[self.active_scene_idx] = new_slot;
        } else {
            self.open_scenes.push(new_slot);
            self.active_scene_idx = self.open_scenes.len() - 1;
        }
        self.scene_closed = false;
        new_id
    }

    /// Pure-CPU scene slot activation (swaps `EngineState` snapshot and per-scene `CommandBus`).
    ///
    /// Separated from GPU/reloader reconciliation so unit tests can verify snapshot fidelity,
    /// dirty state preservation, and per-scene Undo/Redo isolation headlessly.
    pub fn activate_index_cpu(
        &mut self,
        target_idx: usize,
        state: &mut EngineState,
        bus: &mut CommandBus,
    ) -> Result<(Option<PathBuf>, String), String> {
        if target_idx >= self.open_scenes.len() {
            return Err(format!("Open scene index {target_idx} out of bounds"));
        }
        if !self.scene_closed && target_idx == self.active_scene_idx {
            let slot = &self.open_scenes[target_idx];
            return Ok((slot.path.clone(), slot.uri.clone()));
        }

        // 1. Park outgoing active scene (if any)
        if !self.scene_closed && self.active_scene_idx < self.open_scenes.len() {
            let outgoing = &mut self.open_scenes[self.active_scene_idx];
            outgoing.dirty = compute_slot_dirty(outgoing, bus);
            outgoing.entity_count = state.world.entity_count();
            outgoing.snapshot = Some(SceneWorkspaceSnapshot::capture(state));
            let outgoing_bus = std::mem::replace(bus, new_studio_command_bus());
            outgoing.bus = Some(outgoing_bus);
        }

        // 2. Restore target scene snapshot & its isolated CommandBus
        let target = &mut self.open_scenes[target_idx];
        let Some(snap) = target.snapshot.take() else {
            return Err(format!(
                "Scene '{}' has no cached memory snapshot to activate",
                target.name
            ));
        };
        snap.apply_to_state(state);
        *bus = target.bus.take().unwrap_or_else(new_studio_command_bus);
        target.entity_count = state.world.entity_count();
        let watch_path = target.path.clone();
        let uri = target.uri.clone();

        self.active_scene_idx = target_idx;
        self.scene_closed = false;
        Ok((watch_path, uri))
    }

    /// Full runtime activation of an open scene slot by index.
    ///
    /// Guarantees:
    /// - Play mode is stopped first (`host.stop_play()`) so Play mutations never leak into Edit snapshots.
    /// - Per-scene `CommandBus` is swapped cleanly (no cross-scene Undo/Redo).
    /// - `RenderSettings`, `OrbitCamera`, palettes, and bake resolution are restored losslessly.
    /// - `host.reloader` and renderer transient/temporal/painterly histories are reset.
    pub fn activate_index(
        &mut self,
        target_idx: usize,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) -> Result<String, String> {
        if host.mode.is_playing() {
            host.stop_play();
        }
        let (watch_path, uri) =
            self.activate_index_cpu(target_idx, &mut host.state, &mut host.bus)?;
        host.current_scene_uri = uri;
        if let Some(p) = watch_path {
            host.reloader.watch(p);
        } else {
            host.reloader.clear();
        }
        host.renderer.clear_transient_dynamic_textures();
        host.renderer.reset_painterly_history();
        host.renderer.reset_temporal_history();
        host.reconcile_dirty(
            device,
            queue,
            DirtyFlags::REBAKE_SDF | DirtyFlags::UPDATE_PALETTE,
        )?;
        let active_name = self
            .open_scenes
            .get(self.active_scene_idx)
            .map(|s| s.name.clone())
            .unwrap_or_default();
        Ok(active_name)
    }

    /// Close a specific open scene slot by ID (caller is responsible for checking/guarding dirty state).
    /// Returns `Ok(true)` if the active scene changed (requiring editor selection reset).
    pub fn close_slot_by_id(
        &mut self,
        slot_id: u64,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) -> Result<bool, String> {
        let Some(idx) = self.find_by_id(slot_id) else {
            return Ok(false);
        };
        if host.mode.is_playing() {
            host.stop_play();
        }

        let closing_active = !self.scene_closed && idx == self.active_scene_idx;
        if !closing_active {
            self.open_scenes.remove(idx);
            if idx < self.active_scene_idx {
                self.active_scene_idx = self.active_scene_idx.saturating_sub(1);
            }
            return Ok(false);
        }

        // Closing the active slot
        if self.open_scenes.len() > 1 {
            // Remove the closed active slot and activate its neighbor without saving the closed slot
            self.open_scenes.remove(idx);
            let next_idx = idx.min(self.open_scenes.len() - 1);
            // Mark closed temporarily so activate_index_cpu does NOT overwrite neighbor with outgoing state
            self.scene_closed = true;
            self.activate_index(next_idx, device, queue, host)?;
            return Ok(true);
        }

        // Closing the very last open scene -> enter clean "No Scene Open" state
        self.open_scenes.clear();
        self.active_scene_idx = 0;
        self.scene_closed = true;
        host.bus = new_studio_command_bus();
        host.reloader.clear();
        host.current_scene_uri.clear();
        host.state.world = GameWorld::new(SceneMeta {
            name: "No Scene".to_string(),
            ..SceneMeta::default()
        });
        host.state.baked_world_stale = true;
        host.renderer.clear_transient_dynamic_textures();
        host.renderer.reset_painterly_history();
        host.renderer.reset_temporal_history();
        let _ = host.reconcile_dirty(
            device,
            queue,
            DirtyFlags::REBAKE_SDF | DirtyFlags::UPDATE_PALETTE,
        );
        Ok(true)
    }

    /// Find the first dirty open scene whose ID is NOT `keep_id` (used to guard "Close Others").
    pub fn first_dirty_other_slot(&self, keep_id: u64, host_bus: &CommandBus) -> Option<(u64, String)> {
        if self.scene_closed {
            return None;
        }
        for (idx, slot) in self.open_scenes.iter().enumerate() {
            if slot.id == keep_id {
                continue;
            }
            let dirty = if idx == self.active_scene_idx {
                compute_slot_dirty(slot, host_bus)
            } else {
                slot.dirty
            };
            if dirty {
                return Some((slot.id, slot.name.clone()));
            }
        }
        None
    }

    /// Close all open scenes except `keep_id` (activates `keep_id` first if needed).
    /// Returns `Ok(true)` if the active scene changed.
    pub fn close_other_slots(
        &mut self,
        keep_id: u64,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        host: &mut EngineHost,
    ) -> Result<bool, String> {
        let Some(keep_idx) = self.find_by_id(keep_id) else {
            return Ok(false);
        };
        let mut active_changed = false;
        if self.scene_closed || keep_idx != self.active_scene_idx {
            self.activate_index(keep_idx, device, queue, host)?;
            active_changed = true;
        }
        self.open_scenes.retain(|s| s.id == keep_id);
        self.active_scene_idx = 0;
        Ok(active_changed)
    }

    /// Rename any open scene slot matching `old_key` (normalized URI or path) or `old_path`.
    pub fn rename_matching_open_slot(
        &mut self,
        old_uri: &str,
        old_path: Option<&Path>,
        new_name: &str,
        new_path: Option<PathBuf>,
        new_uri: Option<String>,
    ) -> bool {
        let old_uri_norm = normalize_key(old_uri);
        let old_path_norm = old_path.map(|p| normalize_key(&p.to_string_lossy()));
        let mut active_renamed = false;
        for (idx, slot) in self.open_scenes.iter_mut().enumerate() {
            let uri_hit = !old_uri_norm.is_empty()
                && !slot.uri.is_empty()
                && normalize_key(&slot.uri) == old_uri_norm;
            let path_hit = old_path_norm.as_deref().is_some_and(|op| {
                slot.path
                    .as_deref()
                    .map(|sp| normalize_key(&sp.to_string_lossy()) == op)
                    .unwrap_or(false)
            });
            if uri_hit || path_hit {
                slot.name = new_name.to_string();
                if let Some(ref np) = new_path {
                    slot.path = Some(np.clone());
                }
                if let Some(ref nu) = new_uri {
                    slot.uri = nu.clone();
                }
                if let Some(ref mut snap) = slot.snapshot {
                    snap.doc.meta.name = new_name.to_string();
                }
                if !self.scene_closed && idx == self.active_scene_idx {
                    active_renamed = true;
                }
            }
        }
        active_renamed
    }

    /// Build a `SceneDoc` for saving a specific slot (active slot reads `host.state`, background
    /// slot reads its cached `SceneWorkspaceSnapshot`).
    pub fn build_save_doc_for_slot(
        &self,
        slot_id: u64,
        host: &EngineHost,
    ) -> Option<SceneDoc> {
        let idx = self.find_by_id(slot_id)?;
        if !self.scene_closed && idx == self.active_scene_idx {
            Some(SceneDoc::from_world_with_settings(
                &host.state.world,
                Some(host.state.settings.clone()),
                Some(host.state.camera.clone()),
            ))
        } else {
            self.open_scenes
                .get(idx)
                .and_then(|s| s.snapshot.as_ref().map(|snap| snap.doc.clone()))
        }
    }
}

fn compute_slot_dirty(slot: &OpenSceneSlot, bus: &CommandBus) -> bool {
    if slot.base_dirty {
        return true;
    }
    if slot.clean_at_empty_undo && !bus.can_undo() {
        return false;
    }
    bus_document_revision(bus) != slot.saved_revision
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_command::command::{CommandSource, EngineCommand};
    use engine_ecs::components::Transform;
    use engine_ecs::world::EntityBlueprint;

    #[test]
    fn multi_scene_switch_isolates_undo_and_preserves_settings_and_camera() {
        let mut mgr = SceneWorkspaceManager::new();
        let mut state = EngineState::new_default();
        let mut bus = new_studio_command_bus();

        // Register Scene A
        state.world.meta.name = "SceneA".into();
        state.settings.post.bloom_intensity = 0.77;
        state.camera.yaw = 1.23;
        let id_a = mgr.register_loaded_active_slot(
            &state,
            &mut bus,
            "SceneA".into(),
            Some(PathBuf::from("scenes/scene_a.ron")),
            "res://scenes/scene_a.ron".into(),
            None,
            false,
            false,
        );
        assert!(!mgr.is_active_dirty(&bus));

        // Edit Scene A (spawn entity)
        let (rec_a, _) = bus
            .execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::SpawnEntity {
                    blueprint: EntityBlueprint {
                        name: "BoxA".into(),
                        transform: Transform {
                            pos: [1.0, 2.0, 3.0],
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                },
                None,
            )
            .expect("spawn in Scene A");
        assert!(rec_a.affected_entity.is_some());
        assert!(mgr.is_active_dirty(&bus));
        let count_a = state.world.entity_count();

        // Park Scene A and open Scene B
        mgr.park_active_scene_cpu(&state, &mut bus);
        state = EngineState::new_default();
        state.world.meta.name = "SceneB".into();
        state.settings.post.bloom_intensity = 0.15;
        state.camera.yaw = -0.45;
        let id_b = mgr.register_loaded_active_slot(
            &state,
            &mut bus,
            "SceneB".into(),
            Some(PathBuf::from("scenes/scene_b.ron")),
            "res://scenes/scene_b.ron".into(),
            None,
            false,
            false,
        );
        assert_ne!(id_a, id_b);
        assert!(!mgr.is_active_dirty(&bus));
        assert!(
            !bus.can_undo(),
            "Scene B must start with a clean isolated CommandBus"
        );

        // Attempting Undo in Scene B MUST fail and NOT restore Scene A!
        let undo_b = bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::Undo { steps: 1 },
            None,
        );
        assert!(undo_b.is_err());
        assert_eq!(state.world.meta.name, "SceneB");

        // Switch back to Scene A -> RenderSettings, OrbitCamera, entities, dirty & Undo stack restored
        let idx_a = mgr.find_by_id(id_a).unwrap();
        mgr.activate_index_cpu(idx_a, &mut state, &mut bus)
            .expect("activate Scene A");
        assert_eq!(state.world.meta.name, "SceneA");
        assert_eq!(state.world.entity_count(), count_a);
        assert!((state.settings.post.bloom_intensity - 0.77).abs() < 1e-5);
        assert!((state.camera.yaw - 1.23).abs() < 1e-5);
        assert!(mgr.is_active_dirty(&bus));
        assert!(bus.can_undo());

        // Undo in Scene A returns to clean origin!
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::Undo { steps: 1 },
            None,
        )
        .expect("undo Scene A spawn");
        assert_eq!(state.world.entity_count(), count_a - 1);
        assert!(
            !mgr.is_active_dirty(&bus),
            "Undoing back to initial clean state must clear dirty flag"
        );

        // Switch back to Scene B -> Scene B settings & camera still intact
        let idx_b = mgr.find_by_id(id_b).unwrap();
        mgr.activate_index_cpu(idx_b, &mut state, &mut bus)
            .expect("activate Scene B");
        assert_eq!(state.world.meta.name, "SceneB");
        assert!((state.settings.post.bloom_intensity - 0.15).abs() < 1e-5);
        assert!((state.camera.yaw - (-0.45)).abs() < 1e-5);
    }

    #[test]
    fn non_document_commands_do_not_dirty_scene() {
        let mut mgr = SceneWorkspaceManager::new();
        let mut state = EngineState::new_default();
        let mut bus = new_studio_command_bus();
        mgr.register_loaded_active_slot(
            &state,
            &mut bus,
            "CleanScene".into(),
            None,
            String::new(),
            None,
            false,
            false,
        );
        let _ = bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::FrameCamera,
            None,
        );
        let _ = bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::Checkpoint {
                name: "cp1".into(),
            },
            None,
        );
        assert!(
            !mgr.is_active_dirty(&bus),
            "FrameCamera & Checkpoint must not mark scene dirty"
        );
    }

    #[test]
    fn save_outcome_guards_pending_transition_logic() {
        assert!(SaveOutcome::Saved(PathBuf::from("a.ron")).is_saved());
        assert!(!SaveOutcome::Cancelled.is_saved());
        assert!(!SaveOutcome::Failed("disk full".into()).is_saved());
    }

    #[test]
    fn failed_load_unpark_restores_active_scene_and_undo_stack() {
        let mut mgr = SceneWorkspaceManager::new();
        let mut state = EngineState::new_default();
        let mut bus = new_studio_command_bus();
        state.world.meta.name = "OriginalScene".into();
        mgr.register_loaded_active_slot(
            &state,
            &mut bus,
            "OriginalScene".into(),
            None,
            String::new(),
            None,
            false,
            false,
        );
        bus.execute(
            &mut state,
            CommandSource::Ui,
            EngineCommand::SpawnEntity {
                blueprint: EntityBlueprint {
                    name: "KeepMe".into(),
                    ..Default::default()
                },
            },
            None,
        )
        .unwrap();
        let orig_count = state.world.entity_count();

        // Simulate parking before a load that fails mid-flight
        mgr.park_active_scene_cpu(&state, &mut bus);
        state.world = GameWorld::new(SceneMeta::default());
        assert!(!bus.can_undo());

        // Unpark restores world, dirty state, and undo stack
        mgr.unpark_active_scene_cpu(&mut state, &mut bus);
        assert_eq!(state.world.meta.name, "OriginalScene");
        assert_eq!(state.world.entity_count(), orig_count);
        assert!(bus.can_undo());
        assert!(mgr.is_active_dirty(&bus));
    }
}
