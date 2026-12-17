pub mod components_ui;

use crate::i18n::{UiLanguage, t, t_lang, tf};
use engine_anim::{AnimInspectSnapshot, AnimPlayerComp, SkeletonComp};
use engine_assets::codecs::{AssetFormat, GltfExportMode};
use engine_audio::{
    AudioBankComp, AudioBankRuntime, AudioListenerComp, AudioListenerRuntime, AudioRoomComp,
    AudioRoomRuntime, AudioSourceComp, AudioSourceRuntime,
};
use engine_chemistry::{ChemistryInspectSnapshot, EnvironmentFieldComp};
use engine_command::command::EngineCommand;
use engine_core::camera::OrbitCamera;
use engine_destruct::{DestructInspectSnapshot, DestructibleVoxelComp};
use engine_ecs::components::{ClothSheetComp, EntityId, GlobalTransform, Name, ParticleVolumeComp};
use engine_ecs::world::{EntityBlueprint, EntityPatch, GameWorld};
use engine_gameplay::{
    CharacterControllerComp, CharacterInspectSnapshot, NavAgentComp, NavAgentInspectSnapshot,
    NavGridComp, NavGridInspectSnapshot, TriggerInspectSnapshot, TriggerVolumeComp,
};
use engine_gas::{AbilitySystemComp, GasInspectSnapshot};
use glam::{Mat4, Vec3};
use std::path::PathBuf;

/// Per-frame output returned by a component inspector body.
#[derive(Default)]
pub struct ComponentEditOut {
    pub patch: Option<EntityPatch>,
    pub coalesce_key: Option<String>,
}

/// Read-only viewport/scene context supplied to component inspectors each frame
/// (used by `CameraInspector` for "Align to Viewport" and by `AbilitySystemInspector` for live Play debugging).
#[derive(Clone, Debug)]
pub struct InspectorViewportContext {
    pub editor_camera: OrbitCamera,
    pub preview_game_camera: bool,
    pub active_primary_camera_id: Option<EntityId>,
    pub parent_global: Option<Mat4>,
    pub active_in_hierarchy: bool,
    pub is_playing: bool,
    pub gas_snapshot: Option<GasInspectSnapshot>,
    pub anim_snapshot: Option<AnimInspectSnapshot>,
    pub chem_snapshot: Option<ChemistryInspectSnapshot>,
    pub destruct_snapshot: Option<DestructInspectSnapshot>,
    pub destruct_effective_palette: Option<engine_destruct::VoxelPalette>,
    pub char_snapshot: Option<CharacterInspectSnapshot>,
    pub trigger_snapshot: Option<TriggerInspectSnapshot>,
    pub nav_grid_snapshot: Option<NavGridInspectSnapshot>,
    pub nav_agent_snapshot: Option<NavAgentInspectSnapshot>,
    pub audio_listener_rt: Option<AudioListenerRuntime>,
    pub audio_source_rt: Option<AudioSourceRuntime>,
    pub audio_room_rt: Option<AudioRoomRuntime>,
    pub audio_bank_rt: Option<AudioBankRuntime>,
    /// Scene-wide known Wwise/Native audio event names (from `AudioBankComp` event_map).
    pub audio_known_events: Vec<String>,
    /// Scene skeleton catalog `(entity_id, name, bone_and_socket_names)` for `BoneSocketInspector`.
    pub skeleton_entities: Vec<(EntityId, String, Vec<String>)>,
    /// Nearest ancestor entity with `SkeletonComp` for the currently selected entity (for `(Auto Ancestor)`).
    pub ancestor_skeleton_id: Option<EntityId>,
}

impl Default for InspectorViewportContext {
    fn default() -> Self {
        Self {
            editor_camera: OrbitCamera::new_isometric(),
            preview_game_camera: false,
            active_primary_camera_id: None,
            parent_global: None,
            active_in_hierarchy: true,
            is_playing: false,
            gas_snapshot: None,
            anim_snapshot: None,
            chem_snapshot: None,
            destruct_snapshot: None,
            destruct_effective_palette: None,
            char_snapshot: None,
            trigger_snapshot: None,
            nav_grid_snapshot: None,
            nav_agent_snapshot: None,
            audio_listener_rt: None,
            audio_source_rt: None,
            audio_room_rt: None,
            audio_bank_rt: None,
            audio_known_events: Vec::new(),
            skeleton_entities: Vec::new(),
            ancestor_skeleton_id: None,
        }
    }
}

/// Persistent UI draft state for text fields and deferred high-cost particle-count sliders
/// (e.g., `ParticleEmitter.count`, `ClothSheet.cols` / `rows` commit only on drag release!).
#[derive(Default)]
pub struct InspectorUiState {
    pub editing_entity: Option<EntityId>,
    pub name_draft: String,
    pub pcg_recipe_name_draft: String,
    pub new_tag_draft: String,
    pub new_gas_tag_draft: String,
    pub new_attr_name_draft: String,
    pub new_attr_val_draft: f32,
    pub new_param_name_draft: String,
    pub new_param_val_draft: String,
    pub audio_new_sw_group: String,
    pub audio_new_sw_state: String,
    pub audio_new_rtpc_name: String,
    pub audio_new_rtpc_val: f32,
    pub audio_new_bank_name: String,
    pub emitter_count_draft: Option<usize>,
    pub cloth_cols_draft: Option<u32>,
    pub cloth_rows_draft: Option<u32>,
    pub viewport_ctx: InspectorViewportContext,
    pub pending_preview_game_camera: Option<bool>,
    pub pending_extra_commands: Vec<(EngineCommand, Option<String>)>,
    /// Optional 3D/3DGS export request emitted by `SplatAssetRefInspector` or `DestructibleVoxelInspector`:
    /// `(path, entity_filter, explicit_format, explicit_gltf_mode)`.
    pub pending_export_asset:
        Option<(PathBuf, Option<EntityId>, Option<AssetFormat>, Option<GltfExportMode>)>,
    /// Optional URI to live-invalidate & re-import from disk (emitted by `SplatAssetRefInspector`).
    pub pending_reimport_uri: Option<String>,
    /// Currently selected palette slot ID (`1..=255`) inside `DestructibleVoxelInspector`.
    pub destruct_selected_slot: u8,
    /// Optional entity whose external `VoxelRecipe::AssetRef` should be force-reloaded from disk/VFS.
    pub pending_reload_destruct_asset: Option<EntityId>,
    /// Optional entity whose `DestructibleVoxelComp` should be baked inline to `SparseCompressed`.
    pub pending_bake_destruct_inline: Option<EntityId>,
    /// Optional non-fatal status/error message emitted by inspector file actions.
    pub pending_status_message: Option<String>,
    /// Live search filter for currently displayed component cards in Details.
    pub component_search: String,
    /// Live search filter inside the `+ Add Component` popup.
    pub add_comp_search: String,
}

impl InspectorUiState {
    pub fn sync_for_entity(&mut self, id: EntityId, bp: &EntityBlueprint) {
        if self.editing_entity != Some(id) {
            self.editing_entity = Some(id);
            self.name_draft = bp.name.clone();
            self.pcg_recipe_name_draft = bp
                .get_comp::<engine_pcg::PcgWorldComp>("pcg_world")
                .map(|p| p.recipe.name)
                .unwrap_or_default();
            self.new_tag_draft.clear();
            self.new_gas_tag_draft.clear();
            self.new_attr_name_draft.clear();
            self.new_attr_val_draft = 0.0;
            self.new_param_name_draft.clear();
            self.new_param_val_draft.clear();
            self.audio_new_sw_group.clear();
            self.audio_new_sw_state.clear();
            self.audio_new_rtpc_name.clear();
            self.audio_new_rtpc_val = 0.0;
            self.audio_new_bank_name.clear();
            self.destruct_selected_slot = 0;
            self.emitter_count_draft = bp
                .get_comp::<ParticleVolumeComp>("particle_volume")
                .map(|e| e.count);
            self.cloth_cols_draft = bp.get_comp::<ClothSheetComp>("cloth").map(|c| c.cols);
            self.cloth_rows_draft = bp.get_comp::<ClothSheetComp>("cloth").map(|c| c.rows);
        }
    }
}

/// Pluggable Component Inspector Card contract.
/// Adding a new ECS component to the Inspector only requires implementing this trait
/// and adding it to `registered_component_inspectors()`.
pub trait ComponentInspector: Send + Sync {
    fn type_id(&self) -> &'static str;
    fn title(&self) -> &'static str;
    fn icon(&self) -> &'static str;
    fn removable(&self) -> bool {
        true
    }
    /// Whether this component card exposes live Play-mode controls (such as GAS Live Debugger,
    /// Script Hot-Reload, or Game Camera Preview) and handles `is_playing` gating internally.
    fn interactive_in_play(&self) -> bool {
        false
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool;
    fn add_default(&self, bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch;
    fn remove(&self) -> EntityPatch;
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut;
}

/// High-level UE5-style grouping for the 50 registered ECS components in `+ Add Component`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ComponentCategory {
    RenderingGeometry,
    LightingAtmosphere,
    PhysicsDestruction,
    TerrainWorld,
    GameplayAi,
    Audio,
    VfxCurvesCinematics,
    UiInputScripting,
}

impl ComponentCategory {
    pub const ALL: &'static [ComponentCategory] = &[
        ComponentCategory::RenderingGeometry,
        ComponentCategory::LightingAtmosphere,
        ComponentCategory::PhysicsDestruction,
        ComponentCategory::TerrainWorld,
        ComponentCategory::GameplayAi,
        ComponentCategory::Audio,
        ComponentCategory::VfxCurvesCinematics,
        ComponentCategory::UiInputScripting,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ComponentCategory::RenderingGeometry => t("inspector.cat.rendering_geometry") /* Rendering & Geometry */,
            ComponentCategory::LightingAtmosphere => t("inspector.cat.lighting_atmosphere") /* Lighting & Atmosphere */,
            ComponentCategory::PhysicsDestruction => t("inspector.cat.physics_destruction") /* Physics & Destruction */,
            ComponentCategory::TerrainWorld => t("inspector.cat.terrain_world") /* Terrain & World */,
            ComponentCategory::GameplayAi => t("inspector.cat.gameplay_ai") /* Gameplay & AI */,
            ComponentCategory::Audio => t("inspector.cat.audio") /* Audio */,
            ComponentCategory::VfxCurvesCinematics => {
                t("inspector.cat.vfx_curves_cinematics") /* VFX, Curves & Cinematics */
            }
            ComponentCategory::UiInputScripting => {
                t("inspector.cat.ui_input_scripting") /* UI, Input & Scripting */
            }
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            ComponentCategory::RenderingGeometry => t_lang(UiLanguage::EnUs, "inspector.cat.rendering_geometry") /* Rendering & Geometry */,
            ComponentCategory::LightingAtmosphere => t_lang(UiLanguage::EnUs, "inspector.cat.lighting_atmosphere") /* Lighting & Atmosphere */,
            ComponentCategory::PhysicsDestruction => t_lang(UiLanguage::EnUs, "inspector.cat.physics_destruction") /* Physics & Destruction */,
            ComponentCategory::TerrainWorld => t_lang(UiLanguage::EnUs, "inspector.cat.terrain_world") /* Terrain & World */,
            ComponentCategory::GameplayAi => t_lang(UiLanguage::EnUs, "inspector.cat.gameplay_ai") /* Gameplay & AI */,
            ComponentCategory::Audio => t_lang(UiLanguage::EnUs, "inspector.cat.audio") /* Audio */,
            ComponentCategory::VfxCurvesCinematics => {
                t_lang(UiLanguage::EnUs, "inspector.cat.vfx_curves_cinematics") /* VFX, Curves & Cinematics */
            }
            ComponentCategory::UiInputScripting => {
                t_lang(UiLanguage::EnUs, "inspector.cat.ui_input_scripting") /* UI, Input & Scripting */
            }
        }
    }

    pub fn color(self) -> egui::Color32 {
        match self {
            ComponentCategory::RenderingGeometry => crate::theme::CAT_MESH,
            ComponentCategory::LightingAtmosphere => crate::theme::CAT_LIGHT,
            ComponentCategory::PhysicsDestruction => crate::theme::CAT_PHYSICS,
            ComponentCategory::TerrainWorld => crate::theme::CAT_TERRAIN,
            ComponentCategory::GameplayAi => crate::theme::CAT_GAMEPLAY,
            ComponentCategory::Audio => crate::theme::CAT_AUDIO,
            ComponentCategory::VfxCurvesCinematics => crate::theme::CAT_VFX,
            ComponentCategory::UiInputScripting => crate::theme::CAT_SCRIPT,
        }
    }
}

/// Maps each component inspector `type_id()` to one of the 8 UE5 Details categories.
pub fn component_category(type_id: &str) -> ComponentCategory {
    match type_id {
        "transform"
        | "splat_asset_ref"
        | "csg_group"
        | "procedural_sdf"
        | "pixel_material"
        | "material_palette"
        | "custom_normal_map"
        | "semantic_motion"
        | "splat_paint_layer"
        | "sprite_extrude"
        | "vegetation"
        | "geo_form"
        | "arch_build"
        | "cable_cloth"
        | "skeleton"
        | "anim_player"
        | "bone_socket"
        | "procedural_anim"
        | "prefab_ref"
        | "dynamic_splat" => ComponentCategory::RenderingGeometry,

        "video_source" | "custom_render_pass" => ComponentCategory::RenderingGeometry,

        "directional_light"
        | "point_light"
        | "spot_light"
        | "rect_light"
        | "sky_light"
        | "volume"
        | "wind_field"
        | "wind_motor"
        | "wind_responder"
        | "particle_volume" => ComponentCategory::LightingAtmosphere,

        "mpm_body"
        | "cloth_sheet"
        | "force_field"
        | "destructible_voxel"
        | "collider_layer"
        | "surface_material"
        | "buoyancy" => ComponentCategory::PhysicsDestruction,

        "terrain" | "water_body" | "pcg_world" | "environment_field" => ComponentCategory::TerrainWorld,

        "ability_system"
        | "character_controller"
        | "trigger_volume"
        | "nav_grid"
        | "nav_agent"
        | "elemental"
        | "element_brush" => ComponentCategory::GameplayAi,

        "audio_listener" | "audio_source" | "audio_room" | "audio_bank" => {
            ComponentCategory::Audio
        }

        "camera"
        | "virtual_camera"
        | "camera_brain"
        | "sequencer"
        | "spline"
        | "spline_follower"
        | "spline_sweep"
        | "vfx_emitter"
        | "ribbon_trail" => ComponentCategory::VfxCurvesCinematics,

        "script" | "ui_canvas" | "player_input" | "custom_data" => {
            ComponentCategory::UiInputScripting
        }

        _ => ComponentCategory::UiInputScripting,
    }
}

/// Localized display title for any registered `ComponentInspector`.
/// Maps inspector-specific aliases (`splat_asset_ref`, `procedural_sdf`, etc.) to canonical
/// ECS component IDs handled by `crate::i18n::component_display_title`.
fn inspector_display_title(insp: &dyn ComponentInspector) -> &'static str {
    let type_id = insp.type_id();
    if type_id == "transform" {
        return t("inspector.header.transform") /* Transform */;
    }
    let canonical = match type_id {
        "splat_asset_ref" => "splat_asset",
        "procedural_sdf" => "sdf",
        "pixel_material" => "material",
        "cloth_sheet" => "cloth",
        "procedural_anim" => "anim",
        other => other,
    };
    crate::i18n::component_display_title(canonical, insp.title())
}

fn inspector_matches_query(insp: &dyn ComponentInspector, query_lower: &str) -> bool {
    let cat = component_category(insp.type_id());
    let display_title = inspector_display_title(insp);
    display_title.to_lowercase().contains(query_lower)
        || insp.title().to_ascii_lowercase().contains(query_lower)
        || insp.type_id().to_ascii_lowercase().contains(query_lower)
        || cat.label().to_lowercase().contains(query_lower)
        || cat.label_en().to_ascii_lowercase().contains(query_lower)
}

/// Draw the full UE5-style Entity Details panel
/// (Header + Search Bar + Tags/Parent + Categorized Component Cards + `+ Add Component`).
pub fn draw_entity_inspector(
    ui: &mut egui::Ui,
    world: &GameWorld,
    selected_entity: &mut Option<EntityId>,
    editor_camera: &OrbitCamera,
    preview_game_camera: &mut bool,
    active_primary_camera_id: Option<EntityId>,
    is_playing: bool,
    ui_state: &mut InspectorUiState,
    dragged_asset_uri: Option<&str>,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) {
    let Some(sel_id) = *selected_entity else {
        ui.vertical_centered(|ui| {
            ui.add_space(16.0);
            ui.label(t("inspector.header.select_entity_hierarchy_click_inside") /* Select an entity in Hierarchy or click inside the Viewport. */);
            ui.small(t("inspector.header.tip_use_add_component_assemble") /* Tip: Use [+ Add Component] to assemble SDF, MPM, Light, Camera, GAS, or Luau Script nodes. */);
        });
        return;
    };

    let Some(bp) = world.export_blueprint(sel_id) else {
        *selected_entity = None;
        return;
    };
    ui_state.sync_for_entity(sel_id, &bp);

    let active_in_hierarchy = world.is_effective_active(sel_id);
    let sel_e = world.hecs_entity(sel_id);
    let world_pos = sel_e.and_then(|e| {
        world
            .ecs
            .get::<&GlobalTransform>(e)
            .ok()
            .map(|g| g.0.transform_point3(Vec3::ZERO))
    });
    let parent_global = bp.parent.and_then(|pid| {
        world
            .hecs_entity(pid)
            .and_then(|pe| world.ecs.get::<&GlobalTransform>(pe).ok().map(|g| g.0))
    });
    let gas_snapshot = sel_e.and_then(|e| {
        world
            .ecs
            .get::<&AbilitySystemComp>(e)
            .ok()
            .map(|asc| asc.inspect_snapshot())
    });
    let anim_snapshot = sel_e.and_then(|e| {
        let sk_ref = world.ecs.get::<&SkeletonComp>(e).ok();
        world
            .ecs
            .get::<&AnimPlayerComp>(e)
            .ok()
            .map(|ap| ap.inspect_snapshot(sk_ref.as_deref()))
    });
    let chem_snapshot = sel_e.and_then(|e| {
        world
            .ecs
            .get::<&EnvironmentFieldComp>(e)
            .ok()
            .map(|ef| ef.inspect_snapshot())
    });
    let (destruct_snapshot, destruct_effective_palette) = sel_e
        .and_then(|e| {
            world
                .ecs
                .get::<&DestructibleVoxelComp>(e)
                .ok()
                .map(|dv| (Some(dv.inspect_snapshot()), Some(dv.effective_palette())))
        })
        .unwrap_or((None, None));
    let char_snapshot = sel_e.and_then(|e| {
        world
            .ecs
            .get::<&CharacterControllerComp>(e)
            .ok()
            .map(|cc| cc.inspect_snapshot())
    });
    let trigger_snapshot = sel_e.and_then(|e| {
        world
            .ecs
            .get::<&TriggerVolumeComp>(e)
            .ok()
            .map(|tv| tv.inspect_snapshot())
    });
    let nav_grid_snapshot = sel_e.and_then(|e| {
        world
            .ecs
            .get::<&NavGridComp>(e)
            .ok()
            .map(|ng| ng.inspect_snapshot())
    });
    let nav_agent_snapshot = sel_e.and_then(|e| {
        world
            .ecs
            .get::<&NavAgentComp>(e)
            .ok()
            .map(|na| na.inspect_snapshot())
    });
    let audio_listener_rt = sel_e.and_then(|e| {
        world
            .ecs
            .get::<&AudioListenerComp>(e)
            .ok()
            .map(|al| al.runtime.clone())
    });
    let audio_source_rt = sel_e.and_then(|e| {
        world
            .ecs
            .get::<&AudioSourceComp>(e)
            .ok()
            .map(|asrc| asrc.runtime.clone())
    });
    let audio_room_rt = sel_e.and_then(|e| {
        world
            .ecs
            .get::<&AudioRoomComp>(e)
            .ok()
            .map(|ar| ar.runtime.clone())
    });
    let audio_bank_rt = sel_e.and_then(|e| {
        world
            .ecs
            .get::<&AudioBankComp>(e)
            .ok()
            .map(|ab| ab.runtime.clone())
    });
    let audio_known_events: Vec<String> = if audio_source_rt.is_some() {
        let mut evs: Vec<String> = engine_audio::default_gameplay_event_map()
            .into_iter()
            .map(|m| m.event_name)
            .collect();
        for (_, ab) in world.ecs.query::<&AudioBankComp>().iter() {
            for rule in &ab.event_map {
                if !evs.iter().any(|x| x.eq_ignore_ascii_case(&rule.event_name)) {
                    evs.push(rule.event_name.clone());
                }
            }
        }
        evs.sort();
        evs
    } else {
        Vec::new()
    };
    let skeleton_entities = if bp.has_comp("bone_socket") {
        let mut list = Vec::new();
        for (_, (&eid, name_opt, sk)) in world
            .ecs
            .query::<(&EntityId, Option<&Name>, &SkeletonComp)>()
            .iter()
        {
            let name = name_opt
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("Skeleton_{}", eid.0));
            let mut targets: Vec<String> =
                sk.rig.sockets.iter().map(|s| s.name.clone()).collect();
            for b in &sk.rig.bones {
                if !targets.iter().any(|t| t == &b.name) {
                    targets.push(b.name.clone());
                }
            }
            list.push((eid, name, targets));
        }
        list.sort_unstable_by_key(|(eid, _, _)| eid.0);
        list
    } else {
        Vec::new()
    };
    let mut ancestor_skeleton_id = None;
    let mut cursor = bp.parent;
    for _ in 0..64 {
        let Some(pid) = cursor else {
            break;
        };
        if let Some(pe) = world.hecs_entity(pid) {
            if world.ecs.get::<&SkeletonComp>(pe).is_ok() {
                ancestor_skeleton_id = Some(pid);
                break;
            }
            cursor = world.ecs.get::<&engine_ecs::components::Parent>(pe).ok().map(|p| p.0);
        } else {
            break;
        }
    }
    ui_state.viewport_ctx = InspectorViewportContext {
        editor_camera: editor_camera.clone(),
        preview_game_camera: *preview_game_camera,
        active_primary_camera_id,
        parent_global,
        active_in_hierarchy,
        is_playing,
        gas_snapshot,
        anim_snapshot,
        chem_snapshot,
        destruct_snapshot,
        destruct_effective_palette,
        char_snapshot,
        trigger_snapshot,
        nav_grid_snapshot,
        nav_agent_snapshot,
        audio_listener_rt,
        audio_source_rt,
        audio_room_rt,
        audio_bank_rt,
        audio_known_events,
        skeleton_entities,
        ancestor_skeleton_id,
    };
    ui_state.pending_preview_game_camera = None;
    ui_state.pending_extra_commands.clear();

    // ── Optional `.luau` script drag-and-drop onto Details panel ──
    let details_rect = ui.available_rect_before_wrap();
    if !is_playing {
        if let Some(drag_uri) = dragged_asset_uri {
            if drag_uri.to_ascii_lowercase().ends_with(".luau") {
                let hovered = ui.rect_contains_pointer(details_rect);
                if hovered {
                    ui.painter().rect_stroke(
                        details_rect.shrink(2.0),
                        egui::CornerRadius::same(4),
                        egui::Stroke::new(2.0, crate::theme::CAT_SCRIPT),
                        egui::StrokeKind::Inside,
                    );
                    if ui.input(|i| i.pointer.any_released()) {
                        commands_out.push((
                            EngineCommand::PatchEntity {
                                id: sel_id,
                                patch: crate::outliner::make_attach_script_patch(drag_uri, "scripts"),
                            },
                            None,
                        ));
                    }
                }
            }
        }
    }

    egui::ScrollArea::vertical()
        .id_salt("entity_inspector_scroll")
        .show(ui, |ui| {
            if is_playing {
                egui::Frame::new()
                    .fill(egui::Color32::from_rgb(24, 48, 32))
                    .stroke(egui::Stroke::new(1.0, crate::theme::PLAY_GREEN))
                    .corner_radius(egui::CornerRadius::same(4))
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            crate::icons::draw_inline_icon(
                                ui,
                                12.0,
                                crate::icons::IconKind::Play,
                                crate::theme::PLAY_GREEN,
                            );
                            ui.colored_label(
                                crate::theme::PLAY_GREEN,
                                t("inspector.header.play_mode_inspecting_live_simulation") /* PLAY MODE — Inspecting live simulation (Stop to edit) */,
                            );
                        });
                    });
                ui.add_space(4.0);
            }

            // ── 1. Entity Header: [✓] Active | Name | #id | Duplicate | Delete ──
            egui::Frame::new()
                .fill(crate::theme::BG_CARD)
                .stroke(egui::Stroke::new(1.0, crate::theme::BORDER_SUBTLE))
                .corner_radius(egui::CornerRadius::same(4))
                .inner_margin(egui::Margin::same(6))
                .show(ui, |ui| {
                    ui.add_enabled_ui(!is_playing, |ui| {
                        ui.horizontal(|ui| {
                            let mut active = bp.active;
                            let active_resp = ui
                                .checkbox(&mut active, "")
                                .on_hover_text(t("inspector.header.toggle_node_active_cascades_children") /* Toggle Node Active (cascades to children) */);
                            if !is_playing && active_resp.changed() {
                                commands_out.push((
                                    EngineCommand::PatchEntity {
                                        id: sel_id,
                                        patch: EntityPatch {
                                            active: Some(active),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                ));
                            }

                            // Sync name draft when not actively editing (e.g. after Undo/Redo)
                            let name_id = ui.make_persistent_id(("entity_name_edit", sel_id.0));
                            if !ui.memory(|m| m.has_focus(name_id)) && ui_state.name_draft != bp.name {
                                ui_state.name_draft = bp.name.clone();
                            }
                            let name_resp = ui.add(
                                egui::TextEdit::singleline(&mut ui_state.name_draft)
                                    .id(name_id)
                                    .desired_width(140.0),
                            );
                            if !is_playing
                                && (name_resp.lost_focus()
                                    || ui.input(|i| i.key_pressed(egui::Key::Enter)))
                                && ui_state.name_draft != bp.name
                                && !ui_state.name_draft.trim().is_empty()
                            {
                                commands_out.push((
                                    EngineCommand::PatchEntity {
                                        id: sel_id,
                                        patch: EntityPatch {
                                            name: Some(ui_state.name_draft.trim().to_string()),
                                            ..Default::default()
                                        },
                                    },
                                    None,
                                ));
                            }

                            ui.weak(format!("#{}", sel_id.0));

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if !is_playing
                                    && crate::icons::small_icon_button(
                                        ui,
                                        crate::icons::IconKind::Trash,
                                        crate::theme::ERROR_RED,
                                        20.0,
                                    )
                                    .on_hover_text(t("inspector.header.delete_entity_del") /* Delete Entity (Del) */)
                                    .clicked()
                                {
                                    commands_out
                                        .push((EngineCommand::DeleteEntity { id: sel_id }, None));
                                    *selected_entity = None;
                                }
                                if !is_playing
                                    && ui
                                        .small_button(t("inspector.header.dup") /* Dup */)
                                        .on_hover_text(t("inspector.header.duplicate_entity_ctrl_d") /* Duplicate Entity (Ctrl+D) */)
                                        .clicked()
                                {
                                    let mut dup = bp.clone();
                                    dup.id = None;
                                    dup.name = format!("{}_Copy", bp.name);
                                    dup.transform.pos[0] += 0.35;
                                    if let Some(mut m) =
                                        dup.get_comp::<engine_splat::PixelMaterialComp>("material")
                                    {
                                        m.outline_group_id =
                                            (world.entity_count() as u16 + 15).min(60000);
                                        dup.set_comp("material", &m);
                                    }
                                    commands_out.push((
                                        EngineCommand::SpawnEntity { blueprint: dup },
                                        None,
                                    ));
                                }
                            });
                        });
                    });

                    if bp.active && !active_in_hierarchy {
                        ui.colored_label(
                            crate::theme::PAUSE_AMBER,
                            t("inspector.header.inactive_hierarchy_ancestor_node_disabled") /* Inactive in hierarchy (an ancestor node is disabled) */,
                        );
                    } else if !bp.active {
                        ui.colored_label(
                            crate::theme::TEXT_MUTED,
                            t("inspector.header.node_disabled_excluded_from_baking") /* Node is disabled (excluded from baking, raycast & MPM physics) */,
                        );
                    }

                    ui.add_space(4.0);

                    ui.add_enabled_ui(!is_playing, |ui| {
                        // Parent selector (cycle-safe!)
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(t("inspector.header.parent") /* Parent */)
                                    .size(11.5)
                                    .color(crate::theme::TEXT_MUTED),
                            );
                            let root_label = t("inspector.header.root") /* (Root) */;
                            let parent_label = match bp.parent {
                                Some(pid) => world
                                    .hecs_entity(pid)
                                    .and_then(|pe| {
                                        world
                                            .ecs
                                            .get::<&Name>(pe)
                                            .ok()
                                            .map(|n| format!("#{} {}", pid.0, n.0))
                                    })
                                    .unwrap_or_else(|| format!("#{}", pid.0)),
                                None => root_label.to_string(),
                            };
                            let mut next_parent: Option<Option<EntityId>> = None;
                            egui::ComboBox::from_id_salt(("parent_combo", sel_id.0))
                                .selected_text(parent_label)
                                .width(175.0)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(bp.parent.is_none(), root_label)
                                        .clicked()
                                        && bp.parent.is_some()
                                    {
                                        next_parent = Some(None);
                                    }
                                    for &cand in world.entity_ids() {
                                        if world.is_same_or_descendant(cand, sel_id) {
                                            continue;
                                        }
                                        if let Some(ce) = world.hecs_entity(cand) {
                                            let cname = world
                                                .ecs
                                                .get::<&Name>(ce)
                                                .ok()
                                                .map(|n| format!("#{} {}", cand.0, n.0))
                                                .unwrap_or_else(|| format!("#{}", cand.0));
                                            let selected = bp.parent == Some(cand);
                                            if ui.selectable_label(selected, cname).clicked()
                                                && !selected
                                            {
                                                next_parent = Some(Some(cand));
                                            }
                                        }
                                    }
                                });
                            if !is_playing {
                                if let Some(p_opt) = next_parent {
                                    commands_out.push((
                                        EngineCommand::PatchEntity {
                                            id: sel_id,
                                            patch: EntityPatch {
                                                parent: Some(p_opt),
                                                ..Default::default()
                                            },
                                        },
                                        None,
                                    ));
                                }
                            }
                        });

                        // Tags bar (editable pills)
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                egui::RichText::new(t("inspector.header.tags") /* Tags */)
                                    .size(11.5)
                                    .color(crate::theme::TEXT_MUTED),
                            );
                            let mut remove_idx: Option<usize> = None;
                            for (idx, tag) in bp.tags.iter().enumerate() {
                                if ui
                                    .small_button(format!("{tag} x"))
                                    .on_hover_text(t("inspector.header.click_to_remove_tag") /* Click to remove tag */)
                                    .clicked()
                                {
                                    remove_idx = Some(idx);
                                }
                            }
                            if !is_playing {
                                if let Some(idx) = remove_idx {
                                    let mut next_tags = bp.tags.clone();
                                    next_tags.remove(idx);
                                    commands_out.push((
                                        EngineCommand::PatchEntity {
                                            id: sel_id,
                                            patch: EntityPatch {
                                                tags: Some(next_tags),
                                                ..Default::default()
                                            },
                                        },
                                        None,
                                    ));
                                }
                            }
                            let tag_resp = ui.add(
                                egui::TextEdit::singleline(&mut ui_state.new_tag_draft)
                                    .hint_text(t("inspector.header.tag") /* + tag */)
                                    .desired_width(64.0),
                            );
                            let add_clicked = ui.small_button("+").clicked();
                            if !is_playing
                                && (add_clicked
                                    || (tag_resp.lost_focus()
                                        && ui.input(|i| i.key_pressed(egui::Key::Enter))))
                                && !ui_state.new_tag_draft.trim().is_empty()
                            {
                                let new_tag = ui_state.new_tag_draft.trim().to_string();
                                ui_state.new_tag_draft.clear();
                                if !bp.tags.iter().any(|t| t.eq_ignore_ascii_case(&new_tag)) {
                                    let mut next_tags = bp.tags.clone();
                                    next_tags.push(new_tag);
                                    commands_out.push((
                                        EngineCommand::PatchEntity {
                                            id: sel_id,
                                            patch: EntityPatch {
                                                tags: Some(next_tags),
                                                ..Default::default()
                                            },
                                        },
                                        None,
                                    ));
                                }
                            }
                        });
                    });
                });

            ui.add_space(5.0);

            // ── 1.5 UE5 Details Search & [+ Add Component] Action Row ──
            let inspectors = components_ui::registered_component_inspectors();
            let mut missing_components: Vec<&Box<dyn ComponentInspector>> = Vec::new();
            for insp in inspectors {
                if !insp.is_present(&bp) {
                    missing_components.push(insp);
                }
            }

            ui.horizontal(|ui| {
                // Search Details filter
                crate::icons::draw_inline_icon(
                    ui,
                    12.0,
                    crate::icons::IconKind::Search,
                    crate::theme::TEXT_MUTED,
                );
                let search_w = (ui.available_width() - if !is_playing { 92.0 } else { 24.0 }).max(70.0);
                ui.add(
                    egui::TextEdit::singleline(&mut ui_state.component_search)
                        .hint_text(t("inspector.header.search_details") /* Search Details... */)
                        .desired_width(search_w),
                );
                if !ui_state.component_search.is_empty()
                    && ui
                        .small_button("x")
                        .on_hover_text(t("common.clear_search") /* Clear search */)
                        .clicked()
                {
                    ui_state.component_search.clear();
                }

                // Quick [+ Add] component button right alongside Details search (UE5 style)
                if !is_playing && !missing_components.is_empty() {
                    let next_kind = (world.entity_count() as u16 + 20).min(60000);
                    ui.menu_button(
                        egui::RichText::new(t("common.add") /* + Add */)
                            .strong()
                            .color(crate::theme::PLAY_GREEN),
                        |ui| {
                            draw_add_component_menu(
                                ui,
                                sel_id,
                                &bp,
                                next_kind,
                                &missing_components,
                                &mut ui_state.add_comp_search,
                                commands_out,
                            );
                        },
                    );
                }
            });

            ui.add_space(5.0);

            // ── 2. Modular Component Cards (UE5 color-accented, vector-icon headers) ──
            let filter_q = ui_state.component_search.trim().to_lowercase();
            let mut shown_cards = 0usize;

            for insp in inspectors {
                if !insp.is_present(&bp) {
                    continue;
                }
                if !filter_q.is_empty() && !inspector_matches_query(insp.as_ref(), &filter_q) {
                    continue;
                }
                shown_cards += 1;

                let mut remove_clicked = false;
                let mut edit_out = ComponentEditOut::default();
                let (icon_kind, accent_color) =
                    crate::icons::component_icon_and_color(insp.type_id());
                let display_title = inspector_display_title(insp.as_ref());

                let frame_resp = egui::Frame::new()
                    .fill(crate::theme::BG_CARD)
                    .stroke(egui::Stroke::new(1.0, crate::theme::BORDER_SUBTLE))
                    .corner_radius(egui::CornerRadius::same(4))
                    .inner_margin(egui::Margin {
                        left: 9,
                        right: 6,
                        top: 5,
                        bottom: 6,
                    })
                    .show(ui, |ui| {
                        let header_id =
                            ui.make_persistent_id(("comp_card", sel_id.0, insp.type_id()));
                        let mut state =
                            egui::collapsing_header::CollapsingState::load_with_default_open(
                                ui.ctx(),
                                header_id,
                                true,
                            );
                        ui.horizontal(|ui| {
                            let toggle_arrow = if state.is_open() { "v" } else { ">" };
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(toggle_arrow)
                                            .size(10.5)
                                            .color(crate::theme::TEXT_MUTED),
                                    )
                                    .frame(false),
                                )
                                .on_hover_text(t("inspector.header.expand_collapse") /* Expand / Collapse */)
                                .clicked()
                            {
                                state.toggle(ui);
                            }
                            crate::icons::draw_inline_icon(ui, 13.0, icon_kind, accent_color);
                            if ui
                                .add(
                                    egui::Button::new(
                                        egui::RichText::new(display_title)
                                            .strong()
                                            .color(crate::theme::TEXT_PRIMARY),
                                    )
                                    .frame(false),
                                )
                                .clicked()
                            {
                                state.toggle(ui);
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if !is_playing
                                    && insp.removable()
                                    && ui
                                        .add(
                                            egui::Button::new(
                                                egui::RichText::new("x")
                                                    .size(11.0)
                                                    .color(crate::theme::TEXT_MUTED),
                                            )
                                            .frame(false),
                                        )
                                        .on_hover_text(tf("inspector.header.remove_display_title", &[("display_title", &display_title)]) /* Remove {display_title} */)
                                        .clicked()
                                {
                                    remove_clicked = true;
                                }
                            });
                        });

                        state.show_body_unindented(ui, |ui| {
                            ui.separator();
                            if is_playing && !insp.interactive_in_play() {
                                ui.add_enabled_ui(false, |ui| {
                                    let _ = insp.draw_body(ui, sel_id, &bp, world_pos, ui_state);
                                });
                            } else {
                                edit_out = insp.draw_body(ui, sel_id, &bp, world_pos, ui_state);
                            }
                        });
                    });

                // 3px UE5 left accent stripe along the component card
                let card_rect = frame_resp.response.rect;
                let stripe = egui::Rect::from_min_max(
                    egui::pos2(card_rect.left() + 1.0, card_rect.top() + 2.0),
                    egui::pos2(card_rect.left() + 4.0, card_rect.bottom() - 2.0),
                );
                ui.painter().rect_filled(stripe, egui::CornerRadius::same(1), accent_color);

                if !is_playing {
                    if remove_clicked {
                        commands_out.push((
                            EngineCommand::PatchEntity {
                                id: sel_id,
                                patch: insp.remove(),
                            },
                            None,
                        ));
                    } else if let Some(patch) = edit_out.patch {
                        commands_out.push((
                            EngineCommand::PatchEntity { id: sel_id, patch },
                            edit_out.coalesce_key,
                        ));
                    }
                }

                ui.add_space(4.0);
            }

            if shown_cards == 0 && !filter_q.is_empty() {
                ui.vertical_centered(|ui| {
                    ui.add_space(12.0);
                    ui.label(
                        egui::RichText::new(tf("inspector.header.no_components_match_filter_q", &[("filter_q", &filter_q)]) /* No components match "{filter_q}" */)
                        .color(crate::theme::TEXT_MUTED),
                    );
                });
            }

            if let Some(next_preview) = ui_state.pending_preview_game_camera.take() {
                *preview_game_camera = next_preview;
            }
            if !ui_state.pending_extra_commands.is_empty() {
                commands_out.extend(ui_state.pending_extra_commands.drain(..));
            }

            // ── 3. Bottom [+ Add Component] Button (Edit mode only) ──
            if !is_playing && !missing_components.is_empty() {
                ui.add_space(4.0);
                let next_kind = (world.entity_count() as u16 + 20).min(60000);
                ui.vertical_centered(|ui| {
                    ui.menu_button(
                        egui::RichText::new(t("inspector.header.add_component") /* + Add Component */)
                            .strong()
                            .color(crate::theme::ACCENT_BLUE),
                        |ui| {
                            draw_add_component_menu(
                                ui,
                                sel_id,
                                &bp,
                                next_kind,
                                &missing_components,
                                &mut ui_state.add_comp_search,
                                commands_out,
                            );
                        },
                    );
                });
            }
        });
}

fn draw_add_component_menu(
    ui: &mut egui::Ui,
    sel_id: EntityId,
    bp: &EntityBlueprint,
    next_kind: u16,
    missing_components: &[&Box<dyn ComponentInspector>],
    search_buf: &mut String,
    commands_out: &mut Vec<(EngineCommand, Option<String>)>,
) {
    ui.set_min_width(230.0);
    ui.horizontal(|ui| {
        crate::icons::draw_inline_icon(
            ui,
            12.0,
            crate::icons::IconKind::Search,
            crate::theme::TEXT_MUTED,
        );
        ui.add(
            egui::TextEdit::singleline(search_buf)
                .hint_text(t("inspector.header.filter_components") /* Filter components... */)
                .desired_width(180.0),
        );
    });
    ui.separator();

    let query = search_buf.trim().to_lowercase();
    if !query.is_empty() {
        let mut matches = 0usize;
        egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
            for insp in missing_components {
                if !inspector_matches_query(insp.as_ref(), &query) {
                    continue;
                }
                matches += 1;
                let (icon_kind, color) = crate::icons::component_icon_and_color(insp.type_id());
                let title = inspector_display_title(insp.as_ref());
                if crate::icons::icon_label_button(ui, icon_kind, color, title, false).clicked() {
                    commands_out.push((
                        EngineCommand::PatchEntity {
                            id: sel_id,
                            patch: insp.add_default(bp, next_kind),
                        },
                        None,
                    ));
                    search_buf.clear();
                    ui.close_menu();
                }
            }
            if matches == 0 {
                ui.weak(t("inspector.header.no_matching_components") /* No matching components */);
            }
        });
    } else {
        for &cat in ComponentCategory::ALL {
            let items: Vec<&&Box<dyn ComponentInspector>> = missing_components
                .iter()
                .filter(|insp| component_category(insp.type_id()) == cat)
                .collect();
            if items.is_empty() {
                continue;
            }
            ui.menu_button(
                egui::RichText::new(format!("{} ({})", cat.label(), items.len()))
                    .color(cat.color()),
                |ui| {
                    ui.set_min_width(200.0);
                    for insp in items {
                        let (icon_kind, color) =
                            crate::icons::component_icon_and_color(insp.type_id());
                        let title = inspector_display_title(insp.as_ref());
                        if crate::icons::icon_label_button(ui, icon_kind, color, title, false)
                            .clicked()
                        {
                            commands_out.push((
                                EngineCommand::PatchEntity {
                                    id: sel_id,
                                    patch: insp.add_default(bp, next_kind),
                                },
                                None,
                            ));
                            search_buf.clear();
                            ui.close_menu();
                        }
                    }
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn all_50_registered_inspectors_map_to_explicit_categories() {
        let list = components_ui::registered_component_inspectors();
        assert_eq!(list.len(), 67);
        let mut counts: HashMap<ComponentCategory, usize> = HashMap::new();
        for insp in list {
            let cat = component_category(insp.type_id());
            *counts.entry(cat).or_insert(0) += 1;
        }
        // Every single one of the 8 UE5 categories must be populated.
        for &cat in ComponentCategory::ALL {
            assert!(
                counts.get(&cat).copied().unwrap_or(0) > 0,
                "category {:?} has no registered inspectors",
                cat
            );
        }
        assert_eq!(counts.values().sum::<usize>(), 67);
    }
}
