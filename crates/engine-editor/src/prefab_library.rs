//! Project-defined Place Actors. The index stores paths only. Each placement reads the source
//! through the active project's VFS and commits an independent, editable hierarchy.

use crate::asset_preview::{AssetPreviewCache, GridThumb};
use crate::content_browser::{AssetKind, classify_asset_path};
use crate::i18n::{t, tf};
use crate::icons::{IconKind, draw_inline_icon, small_icon_button};
use crate::outliner::{OutlinerClipboardSubtree, PlaceActorsActions, build_spawn_subtrees_batch};
use crate::theme;
use engine_command::command::{CommandSource, EngineCommand};
use engine_ecs::components::{EntityId, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld};
use engine_runtime::host::EngineHost;
use engine_scene::scene_doc::{TRANSIENT_PREFAB_CHILD_TAG, parse_prefab_blueprints};
use engine_vfs::{ProjectContext, Vfs};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Weak};

#[derive(Default)]
pub(crate) struct PrefabLibrary {
    vfs: Option<Weak<dyn Vfs>>,
    dir: String,
    folders: BTreeMap<String, Folder>,
}

#[derive(Default)]
struct Folder {
    expanded: bool,
    entries: Vec<Entry>,
}

struct Entry {
    uri: String,
    search: String,
}

/// Strip both extensions without losing dots or non-ASCII letters inside the name.
pub(crate) fn prefab_name(uri: &str) -> &str {
    let file = uri.rsplit('/').next().unwrap_or(uri);
    file.rsplit_once('.')
        .and_then(|(stem, _)| stem.rsplit_once('.'))
        .map_or(file, |(name, _)| name)
}

impl PrefabLibrary {
    pub(crate) fn invalidate(&mut self) {
        self.vfs = None;
    }

    pub(crate) fn ensure_indexed(&mut self, project: &ProjectContext) {
        let dir = &project.manifest.paths.prefabs;
        if self.dir == *dir
            && self
                .vfs
                .as_ref()
                .and_then(Weak::upgrade)
                .is_some_and(|mounted| Arc::ptr_eq(&mounted, &project.vfs))
        {
            return;
        }

        self.vfs = Some(Arc::downgrade(&project.vfs));
        self.dir.clone_from(dir);
        let previous = std::mem::take(&mut self.folders);
        for path in project.vfs.list_res_dir(dir) {
            if classify_asset_path(&path) != AssetKind::Prefab {
                continue;
            }
            let parent = path.rsplit_once('/').map_or("", |(parent, _)| parent);
            let folder = parent
                .strip_prefix(dir.trim_matches('/'))
                .and_then(|suffix| suffix.strip_prefix('/'))
                .unwrap_or(parent);
            let group = self
                .folders
                .entry(folder.to_string())
                .or_insert_with(|| Folder {
                    expanded: previous.get(folder).is_some_and(|old| old.expanded),
                    entries: Vec::new(),
                });
            group.entries.push(Entry {
                uri: format!("res://{path}"),
                search: path.to_ascii_lowercase(),
            });
        }
    }

    pub(crate) fn all_collapsed(&self) -> bool {
        self.folders.values().all(|f| !f.expanded)
    }

    pub(crate) fn set_expanded(&mut self, expanded: bool) {
        for folder in self.folders.values_mut() {
            folder.expanded = expanded;
        }
    }

    pub(crate) fn draw(
        &mut self,
        ui: &mut egui::Ui,
        vfs: &dyn Vfs,
        previews: &mut AssetPreviewCache,
        needle: &str,
        brush: Option<&str>,
        actions: &mut PlaceActorsActions,
    ) -> usize {
        let color = theme::CAT_PREFAB;
        let mut shown = 0;
        let all = needle.is_empty()
            || t("content.prefabs") /* Prefabs */
                .to_ascii_lowercase()
                .contains(needle);
        ui.horizontal(|ui| {
            draw_inline_icon(ui, 14.0, IconKind::Prefab, color);
            ui.strong(t("content.prefabs") /* Prefabs */);
            if small_icon_button(ui, IconKind::Reset, theme::TEXT_SECONDARY, 18.0)
                .on_hover_text(t("content.refresh") /* Refresh */)
                .clicked()
            {
                previews.invalidate_prefab_thumbnails();
                self.invalidate();
            }
        });
        for (path, folder) in &mut self.folders {
            let matching = folder
                .entries
                .iter()
                .filter(|e| all || e.search.contains(needle));
            let count = matching.clone().count();
            if count == 0 {
                continue;
            }
            shown += count;
            let open = folder.expanded || !needle.is_empty();
            let width = (ui.available_width() - 14.0).max(120.0);
            let (rect, response) =
                ui.allocate_exact_size(egui::vec2(width, 24.0), egui::Sense::click());
            let icon = if open {
                IconKind::TriangleDown
            } else {
                IconKind::TriangleRight
            };
            ui.painter().rect_filled(
                rect,
                4,
                if response.hovered() {
                    theme::BG_HOVER
                } else {
                    egui::Color32::from_rgb(28, 33, 44)
                },
            );
            crate::icons::paint_icon(
                ui.painter(),
                egui::Rect::from_center_size(
                    rect.left_center() + egui::vec2(10., 0.),
                    egui::Vec2::splat(12.),
                ),
                icon,
                color,
            );
            ui.painter()
                .with_clip_rect(rect.shrink2(egui::vec2(2., 0.)))
                .text(
                    rect.left_center() + egui::vec2(23., 0.),
                    egui::Align2::LEFT_CENTER,
                    format!("{path} ({count})"),
                    egui::FontId::proportional(12.),
                    color,
                );
            if response.clicked() && needle.is_empty() {
                folder.expanded = !folder.expanded;
            }
            if !open {
                continue;
            }
            for entry in matching {
                let uri = &entry.uri;
                let active = brush == Some(uri.as_str());
                ui.horizontal(|ui| {
                    let width = (ui.available_width() - 42.).max(90.);
                    let (rect, resp) = ui.allocate_exact_size(egui::vec2(width, 38.), egui::Sense::click_and_drag());
                    if !ui.is_rect_visible(rect) {
                        return;
                    }
                    if resp.hovered() || active {
                        ui.painter().rect_filled(rect, 4, theme::BG_HOVER);
                    }
                    let thumb = previews.get_or_queue_thumb(
                        ui.ctx(), vfs, uri.trim_start_matches("res://"), AssetKind::Prefab, 0,
                    );
                    let image = egui::Rect::from_center_size(
                        rect.left_center() + egui::vec2(20., 0.), egui::Vec2::splat(34.),
                    );
                    if let Some(GridThumb::Prefab(tex, _)) = thumb {
                        ui.painter().image(tex.id(), image,
                            egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.,1.)), egui::Color32::WHITE);
                    } else {
                        crate::icons::paint_icon(ui.painter(), image.shrink(8.), IconKind::Prefab, color);
                    }
                    ui.painter().with_clip_rect(rect).text(
                        rect.left_center() + egui::vec2(44., 0.),
                        egui::Align2::LEFT_CENTER, prefab_name(uri), egui::FontId::proportional(12.5),
                        if active { color } else { theme::TEXT_PRIMARY },
                    );
                    let resp = resp.on_hover_ui(|ui| {
                        ui.strong(prefab_name(uri));
                        if let Some(GridThumb::Prefab(tex, parts)) = thumb {
                            ui.image((tex.id(), egui::Vec2::splat(152.)));
                            crate::asset_preview::draw_prefab_parts(ui, parts);
                        }
                        ui.weak(uri);
                    });
                    if resp.drag_started() {
                        actions.start_drag_asset_uri = Some(uri.clone());
                    }
                    if resp.clicked() {
                        actions.smart_spawn_prefab = Some(uri.clone());
                    }
                    let stamp_tip = t("outliner.use_as_ray_stamp_brush") /* Use as Viewport Ray Stamp Brush */;
                    let stamp = small_icon_button(
                        ui,
                        IconKind::Stamp,
                        if active { color } else { theme::TEXT_MUTED },
                        18.,
                    )
                    .on_hover_text(stamp_tip);
                    if stamp.clicked() || resp.secondary_clicked() {
                        actions.select_stamp_prefab = Some(uri.clone());
                    }
                });
            }
        }
        ui.separator();
        shown
    }
}

/// Keep the source's local coordinates, including the vertical offset of a single-part bundle.
/// A legacy standalone EntityBlueprint instead stores a world-space position, as in Save As Prefab.
fn prepare_parts(
    text: &str,
    uri: &str,
    placement: Option<Transform>,
) -> Result<Vec<EntityBlueprint>, String> {
    use engine_scene::scene_doc::PrefabBundle;
    let mut parts = parse_prefab_blueprints(text, uri)?;
    let bundle = parts.len() > 1
        || (text.contains("entities")
            && ron::from_str::<PrefabBundle>(text)
                .or_else(|_| serde_json::from_str::<PrefabBundle>(text))
                .is_ok_and(|bundle| !bundle.entities.is_empty()));

    if !bundle {
        let bp = &mut parts[0];
        // The backward compatible flat component reader otherwise accepts a malformed JSON
        // bundle as a single empty entity containing a custom component named "entities".
        if bp.has_comp("entities") {
            return Err(format!("Empty or invalid prefab bundle '{uri}'"));
        }
        bp.id = Some(EntityId(1));
        bp.parent = None;
        if let Some(transform) = placement {
            bp.transform.pos = [0.; 3];
            bp.transform = crate::outliner::decompose_mat4_to_transform(
                transform.to_mat4() * bp.transform.to_mat4(),
            );
        }
        return Ok(parts);
    }

    // Rebase into a private ID space first, so even a file with missing IDs and forward
    // parent references cannot accidentally bind to an entity in the destination scene.
    let mut ids = HashMap::new();
    for (i, bp) in parts.iter().enumerate() {
        if let Some(old) = bp.id {
            if ids.insert(old, EntityId(i as u64 + 2)).is_some() {
                return Err(format!("Duplicate prefab entity ID {}", old.0));
            }
        }
    }
    for (i, bp) in parts.iter_mut().enumerate() {
        bp.id = Some(EntityId(i as u64 + 2));
        bp.parent = Some(match bp.parent {
            Some(p) => *ids
                .get(&p)
                .ok_or_else(|| format!("Missing prefab parent {}", p.0))?,
            None => EntityId(1),
        });
    }
    parts.insert(
        0,
        EntityBlueprint {
            id: Some(EntityId(1)),
            name: prefab_name(uri).to_string(),
            transform: placement.unwrap_or_default(),
            ..Default::default()
        },
    );
    Ok(parts)
}

pub(crate) fn prepare_world(
    local: &mut GameWorld,
    vfs: &dyn Vfs,
    uri: &str,
    text: &str,
    placement: Option<Transform>,
) -> Result<(), String> {
    let mut parts = prepare_parts(text, uri, placement)?;
    for bp in &mut parts {
        engine_ecs::validation::validate_transform(&bp.transform, &bp.name)
            .map_err(|diag| diag.message)?;
        bp.tags.retain(|tag| tag != TRANSIENT_PREFAB_CHILD_TAG);
        for (kind, value) in &bp.components {
            if let Some(component) = local.registry.get(kind) {
                component
                    .validate_value(value)
                    .map_err(|e| format!("{} ({kind}): {e}", bp.name))?;
            }
        }
    }

    // Resolve nested references off-scene. Only snapshot their editable entities, without
    // transient child tags or live refs that would duplicate the children on the next reload.
    local.spawn_batch(parts);
    engine_scene::scene_doc::expand_prefab_refs_in_world(local, vfs)?;
    Ok(())
}

fn placement_commands(
    world: &GameWorld,
    vfs: &dyn Vfs,
    uri: &str,
    placement: Option<Transform>,
) -> Result<(EntityId, Vec<EngineCommand>), String> {
    let mut local = GameWorld::with_registry(Default::default(), Arc::clone(&world.registry));
    prepare_world(&mut local, vfs, uri, &vfs.read_res_string(uri)?, placement)?;
    let mut nodes = Vec::with_capacity(local.entity_count());
    let mut stack = vec![(EntityId(1), None)];
    while let Some((id, parent_index)) = stack.pop() {
        let mut bp = local
            .export_blueprint(id)
            .ok_or_else(|| format!("Missing entity {}", id.0))?;
        bp.tags.retain(|tag| tag != TRANSIENT_PREFAB_CHILD_TAG);
        bp.remove_comp("prefab_ref");
        let index = nodes.len();
        nodes.push((bp, parent_index));
        stack.extend(
            local
                .children_of(id)
                .into_iter()
                .rev()
                .map(|id| (id, Some(index))),
        );
    }
    if nodes.len() != local.entity_count() {
        return Err(format!("Cyclic prefab hierarchy '{uri}'"));
    }
    let last = world.entity_ids().iter().map(|id| id.0).max().unwrap_or(0);
    if last.checked_add(nodes.len() as u64 + 1).is_none() {
        return Err("No entity IDs available for prefab placement".into());
    }
    let (roots, commands) = build_spawn_subtrees_batch(
        world,
        &[OutlinerClipboardSubtree { nodes }],
        Some(None),
        false,
    );
    Ok((roots[0], commands))
}

/// One command-bus history entry for the complete hierarchy and one GPU rebuild.
pub(crate) fn place_prefab(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    host: &mut EngineHost,
    uri: &str,
    placement: Option<Transform>,
) -> Option<EntityId> {
    if host.mode.is_playing() {
        return None;
    }
    let (root, commands) = match placement_commands(
        &host.state.world,
        host.project.vfs.as_ref(),
        uri,
        placement,
    ) {
        Ok(plan) => plan,
        Err(e) => {
            host.status_message = tf("shell.failed_loading_prefab_uri_e", &[("uri", &uri), ("e", &e)]) /* Failed loading Prefab {uri}: {e} */;
            return None;
        }
    };
    match host.execute_batch(device, queue, CommandSource::Ui, prefab_name(uri), commands) {
        Ok(rec) => {
            host.status_message = tf("shell.dropped_prefab_uri_message", &[("uri", &uri), ("message", &rec.message)]) /* Dropped Prefab {uri}: {message} */;
            Some(root)
        }
        Err(e) => {
            host.status_message = tf("shell.drop_prefab_uri_failed_e", &[("uri", &uri), ("e", &e)]) /* Drop Prefab {uri} failed: {e} */;
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_command::bus::{CommandBus, EngineState};
    use engine_ecs::components::GlobalTransform;
    use engine_element::{ElementType, ElementalComp};
    use engine_scene::scene_doc::{PrefabBundle, SceneDoc};
    use engine_vfs::DirVfs;
    use std::fs;

    #[test]
    #[ignore = "Supply SPLAX_PREFAB_PROJECT to audit a development project"]
    fn audit_project_prefabs() {
        use crate::asset_preview::turntable::{TurntableCamera, rasterize_turntable};
        use crate::asset_preview::{PreviewPayload, decode_payload_for_path};
        engine_scene::plugins::ensure_builtin_components_registered();
        let root = std::env::var_os("SPLAX_PREFAB_PROJECT").unwrap();
        let project = ProjectContext::discover(Some(std::path::Path::new(&root))).unwrap();
        let mut library = PrefabLibrary::default();
        library.ensure_indexed(&project);
        let entries = library
            .folders
            .values()
            .flat_map(|f| &f.entries)
            .collect::<Vec<_>>();
        assert!(!entries.is_empty());
        let mut sheet = image::RgbImage::new(8 * 152, entries.len().div_ceil(8) as u32 * 152);
        let world = GameWorld::default();
        for (index, entry) in entries.iter().enumerate() {
            let uri = &entry.uri;
            let rel = uri.strip_prefix("res://").unwrap();
            let (_, cmds) = placement_commands(
                &world,
                project.vfs.as_ref(),
                uri,
                Some(Transform::default()),
            )
            .unwrap_or_else(|e| panic!("{uri} {e}"));
            let PreviewPayload::Prefab(data) =
                decode_payload_for_path(project.vfs.as_ref(), rel, 0)
            else {
                panic!("{uri}");
            };
            let model = data.turntable.unwrap_or_else(|| panic!("{uri}")).model;
            println!(
                "{index} {uri} {} entities {} points",
                cmds.len(),
                model.total_splats
            );
            let img =
                rasterize_turntable(&model, &TurntableCamera::prefab_thumbnail(&model), 152, 152);
            for (i, col) in img.pixels.iter().enumerate() {
                sheet.put_pixel(
                    (index % 8 * 152 + i % 152) as u32,
                    (index / 8 * 152 + i / 152) as u32,
                    image::Rgb([col.r(), col.g(), col.b()]),
                );
            }
        }
        sheet
            .save(std::env::temp_dir().join("splax-preview-sheet.png"))
            .unwrap();
    }

    #[test]
    fn project_prefabs_are_cached_searchable_and_refreshable() {
        let dir = std::env::temp_dir().join(format!("splax_index_{}", std::process::id()));
        let trees = dir.join("models/world/植被");
        fs::create_dir_all(&trees).unwrap();
        fs::write(trees.join("青松.v2.prefab.ron"), "{}").unwrap();
        fs::write(trees.join("unrelated.ron"), "{}").unwrap();
        let mut project = ProjectContext {
            manifest: Default::default(),
            vfs: Arc::new(DirVfs::new(dir.clone(), dir.clone())),
            pak_path: None,
        };
        project.manifest.paths.prefabs = "models".into();
        let mut library = PrefabLibrary::default();
        library.ensure_indexed(&project);
        let entries = &library.folders["world/植被"].entries;
        assert_eq!(entries.len(), 1);
        assert_eq!(prefab_name(&entries[0].uri), "青松.v2");
        assert!(entries[0].search.contains("植被/青松"));
        library.set_expanded(true);
        fs::write(trees.join("OldOak.prefab.json"), "{}").unwrap();
        library.ensure_indexed(&project);
        assert_eq!(library.folders["world/植被"].entries.len(), 1);
        library.invalidate();
        library.ensure_indexed(&project);
        assert_eq!(library.folders["world/植被"].entries.len(), 2);
        assert!(!library.all_collapsed());
        project.manifest.paths.prefabs = "other".into();
        library.ensure_indexed(&project);
        assert!(library.folders.is_empty());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn place_bundle_preserves_elemental_hierarchy_and_one_step_history() {
        engine_scene::plugins::ensure_builtin_components_registered();
        let dir = std::env::temp_dir().join(format!("splax_place_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let vfs = DirVfs::new(dir.clone(), dir.clone());
        let leaf = EntityBlueprint {
            id: Some(EntityId(2)),
            parent: Some(EntityId(1)),
            name: "Leaves".into(),
            transform: Transform {
                pos: [0., 2., 0.],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("elemental", &ElementalComp::preset(ElementType::Grass));
        let trunk = EntityBlueprint {
            id: Some(EntityId(1)),
            name: "Trunk".into(),
            transform: Transform {
                pos: [0., 1., 0.],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("elemental", &ElementalComp::preset(ElementType::Earth));
        let bundle = PrefabBundle {
            entities: vec![leaf, trunk],
        };
        let mut state = EngineState::from_world(GameWorld::default());
        let existing = state.world.spawn_blueprint(EntityBlueprint::default());
        let mut bus = CommandBus::new();
        let pose = Transform {
            pos: [23., 42., 0.],
            scale: [2.; 3],
            ..Default::default()
        };
        for text in [
            serde_json::to_string(&bundle).unwrap(),
            ron::to_string(&bundle).unwrap(),
        ] {
            fs::write(dir.join("Oak.prefab.ron"), text).unwrap();
            let count = state.world.entity_count();
            let (root, commands) =
                placement_commands(&state.world, &vfs, "res://Oak.prefab.ron", Some(pose)).unwrap();
            bus.execute_batch(&mut state, CommandSource::Ui, "Oak", commands)
                .unwrap();
            assert_ne!(root, existing);
            let trunk = state.world.children_of(root)[0];
            let leaf = state.world.children_of(trunk)[0];
            assert_eq!(state.world.entity_count(), count + 3);
            assert_eq!(
                state
                    .world
                    .get_comp::<ElementalComp>(trunk)
                    .unwrap()
                    .primary,
                ElementType::Earth
            );
            let p = state
                .world
                .get_comp::<GlobalTransform>(leaf)
                .unwrap()
                .0
                .transform_point3(glam::Vec3::ZERO);
            assert_eq!(p.to_array(), [23., 48., 0.]);
            bus.execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::Undo { steps: 1 },
                None,
            )
            .unwrap();
            assert_eq!(state.world.entity_count(), count);
            assert!(state.world.hecs_entity(root).is_none());
            bus.execute(
                &mut state,
                CommandSource::Ui,
                EngineCommand::Redo { steps: 1 },
                None,
            )
            .unwrap();
            let scene = SceneDoc::from_world(&state.world);
            let restored = ron::from_str::<SceneDoc>(&ron::to_string(&scene).unwrap())
                .unwrap()
                .to_world();
            assert_eq!(restored.parent_of(trunk), Some(root));
            assert_eq!(restored.parent_of(leaf), Some(trunk));
            assert_eq!(
                restored.get_comp::<ElementalComp>(leaf).unwrap().primary,
                ElementType::Grass
            );
            crate::content_browser::save_prefab_hierarchy(
                &restored,
                &restored.export_blueprint(root).unwrap(),
                &dir.join("OakCopy.prefab.ron"),
            )
            .unwrap();
            let mut copy = GameWorld::default();
            let copy_uri = "res://OakCopy.prefab.ron";
            prepare_world(
                &mut copy,
                &vfs,
                copy_uri,
                &vfs.read_res_string(copy_uri).unwrap(),
                None,
            )
            .unwrap();
            let leaf = copy
                .entity_ids()
                .iter()
                .copied()
                .find(|&id| {
                    copy.get_comp::<ElementalComp>(id)
                        .is_some_and(|e| e.primary == ElementType::Grass)
                })
                .unwrap();
            let local_pos = copy
                .get_comp::<GlobalTransform>(leaf)
                .unwrap()
                .0
                .transform_point3(glam::Vec3::ZERO);
            assert_eq!(local_pos.to_array(), [0., 6., 0.]);
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn thumbnail_resolves_external_splats_instead_of_collision_boxes_and_caches_parts() {
        use crate::asset_preview::{PreviewPayload, decode_payload_for_path};
        use engine_assets::codecs::{
            AssetExportOptions, AssetFormat, export_world_buffer_to_bytes,
        };
        use engine_render_config::render_settings::{AnimMode, FootprintShape};
        use engine_splat::types::{SplatGpu, WorldBuffer};
        let dir = std::env::temp_dir().join(format!("splax_prefab_thumb_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let vfs = DirVfs::new(dir.clone(), dir.clone());
        let splat = SplatGpu::new(
            glam::Vec3::ZERO,
            1.,
            [0.02, 0., 0., 0.02, 0., 0.02],
            [143, 196, 73],
            0,
            1,
            FootprintShape::HardDisc,
            0,
            glam::Vec3::Y,
            AnimMode::default(),
            0.,
            0.,
            0.,
        );
        let bytes = export_world_buffer_to_bytes(
            &WorldBuffer::from_splats("Leaves", vec![splat]),
            &AssetExportOptions {
                format: AssetFormat::InkRaw,
                ..Default::default()
            },
        )
        .unwrap();
        fs::write(dir.join("leaves.spxg"), bytes).unwrap();
        let part = EntityBlueprint {
            name: "Leaves".into(),
            transform: Transform {
                pos: [0., 3., 0.],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("elemental", &ElementalComp::preset(ElementType::Grass))
        .with_comp("sdf", &engine_splat::ProceduralSdfComp::default())
        .with_comp(
            "splat_asset",
            &serde_json::json!({"source_uri":"res://leaves.spxg","stylize_pixel":false}),
        );
        let path = "Oak.prefab.json";
        fs::write(
            dir.join(path),
            serde_json::to_string(&PrefabBundle {
                entities: vec![part],
            })
            .unwrap(),
        )
        .unwrap();
        let PreviewPayload::Prefab(p) = decode_payload_for_path(&vfs, path, 0) else {
            panic!()
        };
        let model = p.turntable.unwrap().model;
        assert_eq!(model.total_splats, 1);
        assert_eq!(model.center().to_array(), [0., 3., 0.]);
        let ctx = egui::Context::default();
        let mut cache = AssetPreviewCache::default();
        for _ in 0..2 {
            cache.begin_frame();
            let Some(GridThumb::Prefab(_, parts)) =
                cache.get_or_queue_thumb(&ctx, &vfs, path, AssetKind::Prefab, 0)
            else {
                panic!()
            };
            assert_eq!(parts, &[("Leaves".into(), Some(ElementType::Grass))]);
            // The second frame must use the cached image even without the source file.
            if dir.join("leaves.spxg").exists() {
                fs::remove_file(dir.join("leaves.spxg")).unwrap();
            }
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn invalid_prefab_does_not_prepare_a_partial_spawn_or_reuse_scene_ids() {
        engine_scene::plugins::ensure_builtin_components_registered();
        let dir = std::env::temp_dir().join(format!("splax_bad_prefab_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let vfs = DirVfs::new(dir.clone(), dir.clone());
        let mut world = GameWorld::default();
        world.spawn_blueprint(EntityBlueprint::default());
        for bad in [
            r#"{"entities":[]}"#,
            r#"{"entities":[{"id":2},{"id":2}]}"#,
            r#"{"entities":[{"id":2,"parent":1}]}"#,
            r#"{"entities":[{"id":1,"parent":2},{"id":2,"parent":1}]}"#,
            r#"{"entities":[{"name":"OK"},{"components":{"elemental":{"primary":"bad"}}}]}"#,
            r#"{"components":{"prefab_ref":{"source_uri":"res://bad.prefab.json"}}}"#,
        ] {
            fs::write(dir.join("bad.prefab.json"), bad).unwrap();
            assert!(
                placement_commands(&world, &vfs, "res://bad.prefab.json", None).is_err(),
                "{bad}"
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
