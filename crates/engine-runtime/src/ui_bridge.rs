//! Runtime bridge for `engine-ui` (`UiCanvasComp`):
//! - Collects all active `UiCanvasComp` entities sorted by `layer_order`
//! - Projects 3D `WorldAnchor` nodes via active camera `view * proj`
//! - Performs mouse hover/click hit-testing & emits `UiClickEvent`s
//! - Builds the 2D tinted quad batch for `SplatRenderer::set_ui_overlay_batch`
//! - Provides headless CLI/RPC helpers (`inspect_world_ui`, `click_world_ui_node`, `set_world_ui_text`).

use engine_core::camera::OrbitCamera;
use engine_ecs::components::{EntityId, GlobalTransform, Transform};
use engine_ecs::world::GameWorld;
use engine_ui::{
    ComputedUiNode, UiCanvasComp, UiClickEvent, UiQuadVertex, build_ui_quad_batch,
    compute_ui_layout, hit_test_ui,
};
use glam::{Mat4, Vec3, Vec4};

pub struct UiFrameBatch {
    pub vertices: Vec<UiQuadVertex>,
    pub indices: Vec<u32>,
    pub hovered_node_id: Option<String>,
    pub clicked_events: Vec<UiClickEvent>,
}

fn world_to_screen_px(
    cam: &OrbitCamera,
    viewport_w: u32,
    viewport_h: u32,
    world_pos: Vec3,
) -> Option<[f32; 2]> {
    let u = cam.build_uniform(viewport_w.max(1), viewport_h.max(1), 0.0);
    let view = Mat4::from_cols_array_2d(&u.view);
    let proj = Mat4::from_cols_array_2d(&u.proj);
    let clip = proj * view * Vec4::new(world_pos.x, world_pos.y, world_pos.z, 1.0);
    if clip.w <= 1e-4 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    if !ndc.is_finite() {
        return None;
    }
    let sx = (ndc.x * 0.5 + 0.5) * viewport_w.max(1) as f32;
    let sy = (0.5 - ndc.y * 0.5) * viewport_h.max(1) as f32;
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
    let mut canvases: Vec<(i32, EntityId, UiCanvasComp)> = Vec::new();
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Ok(uc) = world.ecs.get::<&UiCanvasComp>(e) {
            if uc.enabled && uc.render_target.is_none() {
                canvases.push((uc.layer_order, id, (*uc).clone()));
            }
        }
    }
    if canvases.is_empty() {
        return UiFrameBatch {
            vertices: Vec::new(),
            indices: Vec::new(),
            hovered_node_id: None,
            clicked_events: Vec::new(),
        };
    }
    canvases.sort_by_key(|(order, id, _)| (*order, id.0));

    let mut all_nodes: Vec<(EntityId, Vec<ComputedUiNode>)> = Vec::with_capacity(canvases.len());
    for (_, cid, canvas) in &canvases {
        let laid = compute_ui_layout(canvas, viewport_w, viewport_h, |ent_opt, offset| {
            let base = ent_opt
                .and_then(|eid| entity_world_pos(world, EntityId(eid)))
                .unwrap_or(Vec3::ZERO);
            let wp = base + Vec3::from(offset);
            world_to_screen_px(cam, viewport_w, viewport_h, wp)
        });
        all_nodes.push((*cid, laid));
    }

    // Topmost hit-test (highest layer_order first)
    let mut hovered_pair: Option<(EntityId, String, Option<String>)> = None;
    for (cid, nodes) in all_nodes.iter().rev() {
        if let Some(hit_id) = hit_test_ui(nodes, mouse_pos[0], mouse_pos[1]) {
            let ev_name = nodes
                .iter()
                .rev()
                .find(|n| n.id == hit_id)
                .and_then(|n| n.on_click_event.clone());
            hovered_pair = Some((*cid, hit_id, ev_name));
            break;
        }
    }

    let hovered_node_id = hovered_pair.as_ref().map(|(_, id, _)| id.clone());
    let pressed_id = if mouse_left_down {
        hovered_node_id.as_deref()
    } else {
        None
    };

    let mut clicked_events = Vec::new();
    if mouse_left_just_pressed {
        if let Some((cid, nid, ev_name)) = hovered_pair {
            clicked_events.push(UiClickEvent {
                canvas_entity: cid.0,
                node_id: nid,
                event_name: ev_name,
            });
        }
    }

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (_, nodes) in &all_nodes {
        let (v, ix) = build_ui_quad_batch(
            nodes,
            viewport_w,
            viewport_h,
            hovered_node_id.as_deref(),
            pressed_id,
        );
        let base = vertices.len() as u32;
        vertices.extend(v);
        indices.extend(ix.into_iter().map(|i| i + base));
    }

    UiFrameBatch {
        vertices,
        indices,
        hovered_node_id,
        clicked_events,
    }
}

/// Lay out all enabled offscreen-RTT `UiCanvasComp`s (`render_target.is_some()`) into `PendingRttUi` batches.
pub fn build_world_ui_rtt_batches(world: &GameWorld) -> Vec<engine_render::pipeline::PendingRttUi> {
    let mut canvases: Vec<(i32, EntityId, UiCanvasComp)> = Vec::new();
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Ok(uc) = world.ecs.get::<&UiCanvasComp>(e) {
            if uc.enabled
                && uc
                    .render_target
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
            {
                canvases.push((uc.layer_order, id, (*uc).clone()));
            }
        }
    }
    canvases.sort_by_key(|(layer, id, _)| (*layer, id.0));

    let mut batches = Vec::with_capacity(canvases.len());
    for (_, _, uc) in canvases {
        let Some(slot) = uc.render_target.as_deref() else {
            continue;
        };
        let w = uc.render_target_size[0].clamp(16, 4096);
        let h = uc.render_target_size[1].clamp(16, 4096);
        let nodes = compute_ui_layout(&uc, w, h, &|_, _| None);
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

/// Inspect all `UiCanvasComp` trees in `world` (used by `splax ui inspect` and `engine.ui_inspect`).
pub fn inspect_world_ui(world: &GameWorld, entity_filter: Option<EntityId>) -> serde_json::Value {
    let mut canvases = Vec::new();
    for &id in world.entity_ids() {
        if let Some(f) = entity_filter {
            if id != f {
                continue;
            }
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Ok(uc) = world.ecs.get::<&UiCanvasComp>(e) {
            let name = world
                .ecs
                .get::<&engine_ecs::components::Name>(e)
                .map(|n| n.0.clone())
                .unwrap_or_else(|_| format!("Canvas_{}", id.0));
            canvases.push(serde_json::json!({
                "entity_id": id.0,
                "name": name,
                "active": world.is_effective_active(id),
                "canvas": uc.inspect_summary(),
            }));
        }
    }
    serde_json::json!({
        "canvas_count": canvases.len(),
        "canvases": canvases,
    })
}

/// Programmatically trigger a click on a named UI node (used by `splax ui click <node_id>`).
pub fn find_clickable_ui_node(world: &GameWorld, node_id: &str) -> Result<UiClickEvent, String> {
    for &id in world.entity_ids() {
        if !world.is_effective_active(id) {
            continue;
        }
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Ok(uc) = world.ecs.get::<&UiCanvasComp>(e) {
            if !uc.enabled {
                continue;
            }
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
    }
    Err(format!("UI node '{node_id}' not found on any active UiCanvasComp"))
}

/// Programmatically update the text of a named UI node (used by `splax ui set-text`).
pub fn set_world_ui_text(world: &mut GameWorld, node_id: &str, text: &str) -> Result<EntityId, String> {
    let ids: Vec<EntityId> = world.entity_ids().to_vec();
    for id in ids {
        let Some(e) = world.hecs_entity(id) else {
            continue;
        };
        if let Ok(mut uc) = world.ecs.get::<&mut UiCanvasComp>(e) {
            if let Some(node) = uc.find_mut(node_id) {
                node.text = text.to_string();
                return Ok(id);
            }
        }
    }
    Err(format!("UI node '{node_id}' not found on any UiCanvasComp"))
}
