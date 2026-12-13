//! Runtime bridge for `engine-ui` (`UiCanvasComp`):
//! - Collects all active `UiCanvasComp` entities sorted by `layer_order`
//! - Projects 3D `WorldAnchor` nodes via active camera `view * proj`
//! - Performs mouse hover/click hit-testing & emits `UiClickEvent`s
//! - Builds the 2D tinted quad batch for `SplatRenderer::set_ui_overlay_batch`
//! - Provides headless CLI/RPC helpers (`inspect_world_ui`, `click_world_ui_node`, `set_world_ui_text`).

use engine_core::camera::OrbitCamera;
use engine_ecs::components::{EffectiveActive, EntityId, GlobalTransform, Name, Transform};
use engine_ecs::world::GameWorld;
use engine_ui::layout::hit_test_ui_ref;
use engine_ui::{
    ComputedUiNode, UiCanvasComp, UiClickEvent, UiNode, UiQuadVertex, build_ui_quad_batch,
    compute_ui_layout,
};
use glam::{Mat4, Vec3, Vec4};
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

pub struct UiFrameBatch {
    pub vertices: Vec<UiQuadVertex>,
    pub indices: Vec<u32>,
    pub hovered_node_id: Option<String>,
    pub clicked_events: Vec<UiClickEvent>,
}

#[inline]
fn project_world_with_vp(
    vp: Mat4,
    viewport_w: f32,
    viewport_h: f32,
    world_pos: Vec3,
) -> Option<[f32; 2]> {
    let clip = vp * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
    if clip.w <= 1e-4 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if !ndc.is_finite() {
        return None;
    }
    let sx = (ndc.x * 0.5 + 0.5) * viewport_w;
    let sy = (0.5 - ndc.y * 0.5) * viewport_h;
    Some([sx, sy])
}

fn entity_world_pos(world: &GameWorld, eid: EntityId) -> Option<Vec3> {
    let e = world.hecs_entity(eid)?;
    world
        .ecs
        .get::<&GlobalTransform>(e)
        .ok()
        .map(|g| g.0.transform_point3(Vec3::ZERO))
        .or_else(|| {
            world
                .ecs
                .get::<&Transform>(e)
                .ok()
                .map(|t| Vec3::from(t.pos))
        })
}

/// Lay out all active `UiCanvasComp`s in `world`, hit-test mouse hover/click, and build 2D overlay quads.
pub fn build_world_ui_overlay_batch(
    world: &GameWorld,
    cam: &OrbitCamera,
    viewport_w: u32,
    viewport_h: u32,
    mouse_pos: [f32; 2],
    mouse_left_down: bool,
    mouse_left_just_pressed: bool,
) -> UiFrameBatch {
    let mut q = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &UiCanvasComp)>();
    let mut canvases: Vec<(i32, EntityId, &UiCanvasComp)> = q
        .iter()
        .filter_map(|(_, (&id, &eff, uc))| {
            (eff.0 && uc.enabled && uc.render_target.is_none())
                .then_some((uc.layer_order, id, uc))
        })
        .collect();
    if canvases.is_empty() {
        return UiFrameBatch {
            vertices: Vec::new(),
            indices: Vec::new(),
            hovered_node_id: None,
            clicked_events: Vec::new(),
        };
    }
    canvases.sort_unstable_by_key(|(order, id, _)| (*order, id.0));

    // Precompute camera view-projection matrix ONCE lazily (only if a WorldAnchor actually projects)
    let vw_u32 = viewport_w.max(1);
    let vh_u32 = viewport_h.max(1);
    let vw_f = vw_u32 as f32;
    let vh_f = vh_u32 as f32;
    let mut cached_vp: Option<Mat4> = None;

    let mut all_nodes: Vec<(EntityId, Vec<ComputedUiNode>)> = Vec::with_capacity(canvases.len());
    for (_, cid, canvas) in &canvases {
        let laid = compute_ui_layout(canvas, viewport_w, viewport_h, |ent_opt, offset| {
            let vp = *cached_vp.get_or_insert_with(|| {
                let u = cam.build_uniform(vw_u32, vh_u32, 0.0);
                Mat4::from_cols_array_2d(&u.proj) * Mat4::from_cols_array_2d(&u.view)
            });
            let base = ent_opt
                .and_then(|eid| entity_world_pos(world, EntityId(eid)))
                .unwrap_or(Vec3::ZERO);
            let wp = base + Vec3::from(offset);
            project_world_with_vp(vp, vw_f, vh_f, wp)
        });
        all_nodes.push((*cid, laid));
    }

    // Zero-allocation topmost hit-test (highest layer_order first)
    let mut hovered_pair: Option<(EntityId, &str, Option<&str>)> = None;
    for (cid, nodes) in all_nodes.iter().rev() {
        if let Some(hit_id) = hit_test_ui_ref(nodes, mouse_pos[0], mouse_pos[1]) {
            let ev_name = nodes
                .iter()
                .rev()
                .find(|n| n.id == hit_id)
                .and_then(|n| n.on_click_event.as_deref());
            hovered_pair = Some((*cid, hit_id, ev_name));
            break;
        }
    }

    let hovered_id_ref = hovered_pair.map(|(_, id, _)| id);
    let pressed_id = if mouse_left_down {
        hovered_id_ref
    } else {
        None
    };

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (_, nodes) in &all_nodes {
        let (v, ix) = build_ui_quad_batch(
            nodes,
            viewport_w,
            viewport_h,
            hovered_id_ref,
            pressed_id,
        );
        let base = vertices.len() as u32;
        vertices.extend(v);
        indices.extend(ix.into_iter().map(|i| i + base));
    }

    let hovered_node_id = hovered_id_ref.map(str::to_owned);
    let mut clicked_events = Vec::new();
    if mouse_left_just_pressed {
        if let Some((cid, nid, ev_name)) = hovered_pair {
            clicked_events.push(UiClickEvent {
                canvas_entity: cid.0,
                node_id: nid.to_owned(),
                event_name: ev_name.map(str::to_owned),
            });
        }
    }

    UiFrameBatch {
        vertices,
        indices,
        hovered_node_id,
        clicked_events,
    }
}

fn hash_ui_node_recursive(node: &UiNode, h: &mut DefaultHasher) {
    node.id.hash(h);
    node.visible.hash(h);
    if !node.visible {
        return;
    }
    (node.kind as u8).hash(h);
    (node.anchor as u8).hash(h);
    for f in node.pos {
        f.to_bits().hash(h);
    }
    for f in node.size {
        f.to_bits().hash(h);
    }
    for f in node.padding {
        f.to_bits().hash(h);
    }
    node.bg_color.hash(h);
    node.border_color.hash(h);
    node.border_width.to_bits().hash(h);
    node.text.hash(h);
    node.text_color.hash(h);
    node.font_scale.to_bits().hash(h);
    node.font_style.hash(h);
    node.value.to_bits().hash(h);
    node.fill_color.hash(h);
    node.image_uri.hash(h);
    node.on_click_event.hash(h);
    node.children.len().hash(h);
    for c in &node.children {
        hash_ui_node_recursive(c, h);
    }
}

fn hash_rtt_canvas(id: EntityId, uc: &UiCanvasComp, h: &mut DefaultHasher) {
    id.0.hash(h);
    uc.enabled.hash(h);
    uc.layer_order.hash(h);
    uc.pixel_scale.hash(h);
    uc.render_target.hash(h);
    uc.render_target_size.hash(h);
    hash_ui_node_recursive(&uc.root, h);
}

/// Lay out all enabled offscreen-RTT `UiCanvasComp`s (`render_target.is_some()`) into `PendingRttUi` batches.
pub fn build_world_ui_rtt_batches(world: &GameWorld) -> Vec<engine_render::pipeline::PendingRttUi> {
    let mut q = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &UiCanvasComp)>();
    let mut canvases: Vec<(i32, EntityId, &UiCanvasComp)> = q
        .iter()
        .filter_map(|(_, (&id, &eff, uc))| {
            (eff.0
                && uc.enabled
                && uc
                    .render_target
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty()))
            .then_some((uc.layer_order, id, uc))
        })
        .collect();
    if canvases.is_empty() {
        return Vec::new();
    }
    canvases.sort_unstable_by_key(|(layer, id, _)| (*layer, id.0));

    let mut batches = Vec::with_capacity(canvases.len());
    for (_, _, uc) in canvases {
        let Some(slot) = uc.render_target.as_deref() else {
            continue;
        };
        let w = uc.render_target_size[0].clamp(16, 4096);
        let h = uc.render_target_size[1].clamp(16, 4096);
        let nodes = compute_ui_layout(uc, w, h, &|_, _| None);
        let (vertices, indices) = build_ui_quad_batch(&nodes, w, h, None, None);
        batches.push(engine_render::pipeline::PendingRttUi {
            target_slot: slot.trim().to_string(),
            width: w,
            height: h,
            vertices,
            indices,
        });
    }
    batches
}

/// Dirty-checked offscreen-RTT `UiCanvasComp` batch builder: hashes canvas state per target slot
/// and skips layout, quad generation, and `mark_content_dirty()` (avoiding 60 Hz 10-level GPU mipmap
/// regens) whenever a slot's UI state is unchanged and already rendered into `dyn_textures`.
pub(crate) fn build_dirty_world_ui_rtt_batches(
    world: &GameWorld,
    last_ui_rtt_state: &mut HashMap<String, (u64, u64, u64)>,
    dyn_textures: &engine_render::dynamic_textures::DynamicTexturePool,
) -> Vec<engine_render::pipeline::PendingRttUi> {
    let mut q = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &UiCanvasComp)>();
    let mut canvases: Vec<(i32, EntityId, &str, &UiCanvasComp)> = q
        .iter()
        .filter_map(|(_, (&id, &eff, uc))| {
            if !eff.0 || !uc.enabled {
                return None;
            }
            let slot = uc.render_target.as_deref()?.trim();
            if slot.is_empty() {
                return None;
            }
            Some((uc.layer_order, id, slot, uc))
        })
        .collect();

    if canvases.is_empty() {
        last_ui_rtt_state.clear();
        return Vec::new();
    }
    canvases.sort_unstable_by_key(|(layer, id, _, _)| (*layer, id.0));

    // Hash all canvases targeting each normalized slot so unchanged slots skip re-rendering cleanly
    let mut slot_hashes: HashMap<String, DefaultHasher> = HashMap::new();
    for &(_, id, slot, uc) in &canvases {
        let key = engine_render::dynamic_textures::normalize_slot_name(slot)
            .trim()
            .to_string();
        let hasher = slot_hashes.entry(key).or_default();
        hash_rtt_canvas(id, uc, hasher);
    }

    let final_hashes: HashMap<String, u64> = slot_hashes
        .into_iter()
        .map(|(k, h)| (k, h.finish()))
        .collect();
    last_ui_rtt_state.retain(|k, _| final_hashes.contains_key(k));

    let mut dirty_slots: HashMap<String, bool> = HashMap::with_capacity(final_hashes.len());
    for (slot_key, &hash) in &final_hashes {
        let entry_opt = dyn_textures.get(slot_key);
        let cur_gen = entry_opt.map(|e| e.generation).unwrap_or(0);
        let cur_ver = entry_opt.map(|e| e.content_version).unwrap_or(0);
        let already_rendered = entry_opt.is_some()
            && last_ui_rtt_state
                .get(slot_key)
                .is_some_and(|&(prev_hash, pre_gen, pre_ver)| {
                    prev_hash == hash && (cur_gen != pre_gen || cur_ver != pre_ver)
                });
        if !already_rendered {
            dirty_slots.insert(slot_key.clone(), true);
            last_ui_rtt_state.insert(slot_key.clone(), (hash, cur_gen, cur_ver));
        }
    }

    if dirty_slots.is_empty() {
        return Vec::new();
    }

    let mut batches = Vec::with_capacity(canvases.len());
    for (_, _, slot, uc) in canvases {
        let key = engine_render::dynamic_textures::normalize_slot_name(slot).trim();
        if !dirty_slots.contains_key(key) {
            continue;
        }
        let w = uc.render_target_size[0].clamp(16, 4096);
        let h = uc.render_target_size[1].clamp(16, 4096);
        let nodes = compute_ui_layout(uc, w, h, &|_, _| None);
        let (vertices, indices) = build_ui_quad_batch(&nodes, w, h, None, None);
        batches.push(engine_render::pipeline::PendingRttUi {
            target_slot: slot.to_string(),
            width: w,
            height: h,
            vertices,
            indices,
        });
    }
    batches
}

/// Inspect all `UiCanvasComp` trees in `world` (used by `splax ui inspect` and `engine.ui_inspect`).
pub fn inspect_world_ui(world: &GameWorld, entity_filter: Option<EntityId>) -> serde_json::Value {
    let mut q = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, Option<&Name>, &UiCanvasComp)>();
    let mut entries: Vec<(EntityId, bool, Option<&Name>, &UiCanvasComp)> = q
        .iter()
        .filter_map(|(_, (&id, &eff, nm, uc))| {
            if let Some(f) = entity_filter {
                if id != f {
                    return None;
                }
            }
            Some((id, eff.0, nm, uc))
        })
        .collect();
    entries.sort_unstable_by_key(|(id, _, _, _)| id.0);

    let mut canvases = Vec::with_capacity(entries.len());
    for (id, active, nm, uc) in entries {
        let name = nm
            .map(|n| n.0.clone())
            .unwrap_or_else(|| format!("Canvas_{}", id.0));
        canvases.push(serde_json::json!({
            "entity_id": id.0,
            "name": name,
            "active": active,
            "canvas": uc.inspect_summary(),
        }));
    }
    serde_json::json!({
        "canvas_count": canvases.len(),
        "canvases": canvases,
    })
}

/// Programmatically trigger a click on a named UI node (used by `splax ui click <node_id>`).
pub fn find_clickable_ui_node(world: &GameWorld, node_id: &str) -> Result<UiClickEvent, String> {
    let mut q = world
        .ecs
        .query::<(&EntityId, &EffectiveActive, &UiCanvasComp)>();
    let mut entries: Vec<(EntityId, &UiCanvasComp)> = q
        .iter()
        .filter_map(|(_, (&id, &eff, uc))| (eff.0 && uc.enabled).then_some((id, uc)))
        .collect();
    entries.sort_unstable_by_key(|(id, _)| id.0);
    for (id, uc) in entries {
        if let Some(node) = uc.find(node_id) {
            if !node.visible {
                return Err(format!("UI node '{node_id}' is currently hidden"));
            }
            return Ok(UiClickEvent {
                canvas_entity: id.0,
                node_id: node.id.clone(),
                event_name: node.on_click_event.clone(),
            });
        }
    }
    Err(format!("UI node '{node_id}' not found on any active UiCanvasComp"))
}

/// Programmatically update the text of a named UI node (used by `splax ui set-text`).
pub fn set_world_ui_text(world: &mut GameWorld, node_id: &str, text: &str) -> Result<EntityId, String> {
    let mut entries: Vec<(EntityId, engine_ecs::hecs::Entity)> = world
        .ecs
        .query::<(&EntityId, &UiCanvasComp)>()
        .iter()
        .map(|(e, (&id, _))| (id, e))
        .collect();
    entries.sort_unstable_by_key(|(id, _)| id.0);
    for (id, e) in entries {
        if let Ok(mut uc) = world.ecs.get::<&mut UiCanvasComp>(e) {
            if let Some(node) = uc.find_mut(node_id) {
                node.text = text.to_string();
                return Ok(id);
            }
        }
    }
    Err(format!("UI node '{node_id}' not found on any UiCanvasComp"))
}
