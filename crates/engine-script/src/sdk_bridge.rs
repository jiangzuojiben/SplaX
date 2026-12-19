//! Phase 2 Complete Closed-Source Game SDK & Godot-Style Stub Luau Bindings.
//! Augments `ctx` with:
//! - `ctx.world` expansions (`spawn_prefab`, `spawn_entity`, `get/set_rot`, `get/set_scale`, `set_transform`,
//!   `get_name`, `is_active`, `get/add/remove_tag`, `get_parent`, `get_children`, `set_parent`,
//!   `get/set_custom`, `raycast`, `overlap_sphere`)
//! - `ctx.input` expansions (`just_released`, `mouse_pos`, `mouse_delta`, `mouse_pressed`,
//!   `mouse_just_pressed`, `mouse_wheel`, `set_cursor_locked`, `is_action_pressed`,
//!   `action_just_pressed`, `action_axis`, `screen_to_world_ray`)
//! - `ctx.camera` (`get_pos`, `set_pose`, `look_at`, `set_fov`, `set_active`, `shake`, `world_to_screen`)
//! - `ctx.ui` (`set_text`, `set_visible`, `set_progress`, `set_color`, `create_node`, `remove_node`,
//!   `was_clicked`, `inspect`)
//! - `ctx.scene` (`load`, `reload`, `current`)
//! - `ctx.storage` (`save_json`, `load_json`, `exists`, `delete`, `list` — sandboxed `user://` via VFS)
//! - `ctx.data` (`load_json`, `load_ron` — sandboxed `res://` via VFS)
//! - `ctx.game_state` (persistent table surviving `ctx.scene.load`) & `ctx.self_state` (per-entity state)
//! - `ctx.bus` (`emit`, `on`, `off`) & `ctx.timer` (`after`, `every`, `cancel`)
//! - `ctx.gas`, `ctx.anim`, `ctx.audio`, `ctx.paint`, `ctx.sprite`, `ctx.pcg`, `ctx.destruct` expansions.

use crate::commands::{
    ScriptBusEvent, ScriptCameraAction, ScriptCommand, ScriptPaintAction, ScriptSceneAction,
};
use crate::gas_bridge::{FrameBridge, finite_f32, parse_rgb, parse_vec3};
use engine_ecs::components::{EntityId, Transform};
use engine_ecs::world::EntityBlueprint;
use engine_gas::AbilityDef;
use engine_ui::{UiAnchor, UiNode, UiNodeKind};
use glam::{Mat4, Vec3, Vec4};
use mlua::{Function, Lua, LuaSerdeExt, Result as LuaResult, Table, Value};
use std::cell::RefCell;

fn parse_rgba(val: &Value) -> Option<[u8; 4]> {
    let Value::Table(t) = val else {
        return None;
    };
    let r: f32 = t.get(1).ok()?;
    let g: f32 = t.get(2).ok()?;
    let b: f32 = t.get(3).ok()?;
    let a: f32 = t.get(4).unwrap_or(255.0);
    Some([
        r.clamp(0.0, 255.0) as u8,
        g.clamp(0.0, 255.0) as u8,
        b.clamp(0.0, 255.0) as u8,
        a.clamp(0.0, 255.0) as u8,
    ])
}

fn vec3_to_table(lua: &Lua, v: [f32; 3]) -> LuaResult<Table> {
    let t = lua.create_table()?;
    t.set(1, v[0])?;
    t.set(2, v[1])?;
    t.set(3, v[2])?;
    t.set("x", v[0])?;
    t.set("y", v[1])?;
    t.set("z", v[2])?;
    Ok(t)
}

fn vec2_to_table(lua: &Lua, v: [f32; 2]) -> LuaResult<Table> {
    let t = lua.create_table()?;
    t.set(1, v[0])?;
    t.set(2, v[1])?;
    t.set("x", v[0])?;
    t.set("y", v[1])?;
    Ok(t)
}

fn compute_view_proj(eye: [f32; 3], target: [f32; 3], fov_deg: f32, vw: u32, vh: u32) -> Mat4 {
    let aspect = (vw.max(1) as f32) / (vh.max(1) as f32);
    let e = Vec3::from(eye);
    let t = Vec3::from(target);
    let view = if (t - e).length_squared() < 1e-6 {
        Mat4::look_at_rh(e, e + Vec3::new(0.0, 0.0, -1.0), Vec3::Y)
    } else {
        let dir = (t - e).normalize();
        let up = if dir.y.abs() > 0.98 { Vec3::Z } else { Vec3::Y };
        Mat4::look_at_rh(e, t, up)
    };
    let proj = Mat4::perspective_rh(fov_deg.clamp(15.0, 120.0).to_radians(), aspect, 0.1, 250.0);
    proj * view
}

fn parse_mouse_button(v: Value) -> Option<usize> {
    match v {
        Value::Integer(i) => match i {
            0 => Some(0),
            1 => Some(1),
            2 => Some(2),
            _ => None,
        },
        Value::Number(n) => match n as i32 {
            0 => Some(0),
            1 => Some(1),
            2 => Some(2),
            _ => None,
        },
        Value::String(s) => match s.to_str().ok()?.to_ascii_lowercase().as_str() {
            "left" | "mouse_left" | "lmb" => Some(0),
            "right" | "mouse_right" | "rmb" => Some(1),
            "middle" | "mouse_middle" | "mmb" => Some(2),
            _ => None,
        },
        _ => None,
    }
}

fn parse_ui_node_from_lua(lua: &Lua, spec: &Table) -> LuaResult<UiNode> {
    let json_val: serde_json::Value = lua.from_value(Value::Table(spec.clone()))?;
    if let Ok(node) = serde_json::from_value::<UiNode>(json_val) {
        return Ok(node);
    }
    // Forgiving builder for ergonomic Luau tables `{ id="...", kind="label", text="...", pos={x,y}, size={w,h} }`
    let mut node = UiNode::default();
    if let Ok(id) = spec.get::<String>("id") {
        node.id = id;
    }
    if let Ok(kind_s) = spec.get::<String>("kind") {
        node.kind = match kind_s.to_ascii_lowercase().as_str() {
            "label" => UiNodeKind::Label,
            "button" => UiNodeKind::Button,
            "progress_bar" | "progressbar" | "bar" => UiNodeKind::ProgressBar,
            "image" => UiNodeKind::Image,
            "world_anchor" | "worldanchor" => UiNodeKind::WorldAnchor,
            _ => UiNodeKind::Panel,
        };
    }
    if let Ok(anchor_s) = spec.get::<String>("anchor") {
        node.anchor = match anchor_s.to_ascii_lowercase().as_str() {
            "top_center" => UiAnchor::TopCenter,
            "top_right" => UiAnchor::TopRight,
            "center_left" => UiAnchor::CenterLeft,
            "center" => UiAnchor::Center,
            "center_right" => UiAnchor::CenterRight,
            "bottom_left" => UiAnchor::BottomLeft,
            "bottom_center" => UiAnchor::BottomCenter,
            "bottom_right" => UiAnchor::BottomRight,
            "stretch" => UiAnchor::Stretch,
            _ => UiAnchor::TopLeft,
        };
    }
    if let Ok(vis) = spec.get::<bool>("visible") {
        node.visible = vis;
    }
    if let Ok(txt) = spec.get::<String>("text") {
        node.text = txt;
    }
    if let Ok(v) = spec.get::<f32>("value") {
        node.value = v.clamp(0.0, 1.0);
    }
    if let Ok(fs) = spec.get::<f32>("font_scale") {
        node.font_scale = fs.clamp(1.0, 8.0);
    }
    if let Ok(bw) = spec.get::<f32>("border_width") {
        node.border_width = bw.clamp(0.0, 16.0);
    }
    if let Ok(pos_t) = spec.get::<Table>("pos") {
        let x: f32 = pos_t.get(1).or_else(|_| pos_t.get("x")).unwrap_or(0.0);
        let y: f32 = pos_t.get(2).or_else(|_| pos_t.get("y")).unwrap_or(0.0);
        node.pos = [x, y];
    }
    if let Ok(sz_t) = spec.get::<Table>("size") {
        let w: f32 = sz_t.get(1).or_else(|_| sz_t.get("w")).unwrap_or(160.0);
        let h: f32 = sz_t.get(2).or_else(|_| sz_t.get("h")).unwrap_or(32.0);
        node.size = [w, h];
    }
    if let Ok(v) = spec.get::<Value>("bg_color") {
        if let Some(c) = parse_rgba(&v) {
            node.bg_color = c;
        }
    }
    if let Ok(v) = spec.get::<Value>("border_color") {
        if let Some(c) = parse_rgba(&v) {
            node.border_color = c;
        }
    }
    if let Ok(v) = spec.get::<Value>("text_color") {
        if let Some(c) = parse_rgba(&v) {
            node.text_color = c;
        }
    }
    if let Ok(v) = spec.get::<Value>("fill_color") {
        if let Some(c) = parse_rgba(&v) {
            node.fill_color = c;
        }
    }
    if let Ok(ev) = spec.get::<String>("on_click_event") {
        node.on_click_event = Some(ev);
    }
    if let Ok(we) = spec.get::<u64>("world_entity") {
        node.world_entity = Some(we);
    }
    if let Ok(wo) = spec.get::<Value>("world_offset") {
        if let Ok(v) = parse_vec3(&wo) {
            node.world_offset = v;
        }
    }
    Ok(node)
}

/// Attach all Phase 2 SDK APIs and Godot-style state tables onto `ctx` (or shared `ctx` prototype).
/// All closures are stateless and read dynamic invocation context (`current_owner`, etc.) from `FrameBridge`.
pub(crate) fn attach_sdk_apis(
    lua: &Lua,
    ctx: &Table,
    _owner: EntityId,
    self_state: Option<Table>,
    game_state: Option<Table>,
) -> LuaResult<()> {
    if let Some(st) = self_state {
        ctx.set("self_state", st)?;
    }
    if let Some(gs) = game_state {
        ctx.set("game_state", gs)?;
    }
    ctx.set(
        "error",
        lua.create_function(|lua, msg: String| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().logs.push(crate::commands::ScriptLogEntry {
                    level: crate::commands::ScriptLogLevel::Error,
                    source: "Luau".to_string(),
                    message: msg,
                });
            }
            Ok(())
        })?,
    )?;

    // ── 1. Expand ctx.world ──
    if let Ok(world_api) = ctx.get::<Table>("world") {
        world_api.set(
            "get_rot",
            lua.create_function(|lua, eid: u64| -> LuaResult<Value> {
                let r = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .and_then(|b| b.borrow().rotations.get(&EntityId(eid)).copied());
                match r {
                    Some(v) => Ok(Value::Table(vec3_to_table(lua, v)?)),
                    None => Ok(Value::Nil),
                }
            })?,
        )?;
        world_api.set(
            "set_rot",
            lua.create_function(|lua, (eid, v): (u64, Value)| -> LuaResult<()> {
                let rot_deg = parse_vec3(&v)?;
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    br.rotations.insert(EntityId(eid), rot_deg);
                    br.commands.push(ScriptCommand::SetRotation {
                        entity: EntityId(eid),
                        rot_deg,
                    });
                }
                Ok(())
            })?,
        )?;
        world_api.set(
            "get_scale",
            lua.create_function(|lua, eid: u64| -> LuaResult<Value> {
                let s = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .and_then(|b| b.borrow().scales.get(&EntityId(eid)).copied());
                match s {
                    Some(v) => Ok(Value::Table(vec3_to_table(lua, v)?)),
                    None => Ok(Value::Nil),
                }
            })?,
        )?;
        world_api.set(
            "set_scale",
            lua.create_function(|lua, (eid, v): (u64, Value)| -> LuaResult<()> {
                let scale = parse_vec3(&v)?;
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    br.scales.insert(EntityId(eid), scale);
                    br.commands.push(ScriptCommand::SetScale {
                        entity: EntityId(eid),
                        scale,
                    });
                }
                Ok(())
            })?,
        )?;
        world_api.set(
            "set_transform",
            lua.create_function(|lua, (eid, tr_tbl): (u64, Table)| -> LuaResult<()> {
                let id = EntityId(eid);
                let mut tr = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| {
                        let br = b.borrow();
                        Transform {
                            pos: br.positions.get(&id).copied().unwrap_or([0.0; 3]),
                            rot_deg: br.rotations.get(&id).copied().unwrap_or([0.0; 3]),
                            scale: br.scales.get(&id).copied().unwrap_or([1.0; 3]),
                        }
                    })
                    .unwrap_or_default();
                if let Ok(v) = tr_tbl.get::<Value>("pos") {
                    if !matches!(v, Value::Nil) {
                        tr.pos = parse_vec3(&v)?;
                    }
                }
                if let Ok(v) = tr_tbl.get::<Value>("rot_deg") {
                    if !matches!(v, Value::Nil) {
                        tr.rot_deg = parse_vec3(&v)?;
                    }
                }
                if let Ok(v) = tr_tbl.get::<Value>("scale") {
                    if !matches!(v, Value::Nil) {
                        tr.scale = parse_vec3(&v)?;
                    }
                }
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    br.positions.insert(id, tr.pos);
                    br.rotations.insert(id, tr.rot_deg);
                    br.scales.insert(id, tr.scale);
                    br.commands.push(ScriptCommand::SetTransform {
                        entity: id,
                        transform: tr,
                    });
                }
                Ok(())
            })?,
        )?;
        world_api.set(
            "get_name",
            lua.create_function(|lua, eid: u64| -> LuaResult<Option<String>> {
                Ok(lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .and_then(|b| b.borrow().names.get(&EntityId(eid)).cloned()))
            })?,
        )?;
        world_api.set(
            "is_active",
            lua.create_function(|lua, eid: u64| -> LuaResult<bool> {
                Ok(lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .and_then(|b| b.borrow().active.get(&EntityId(eid)).copied())
                    .unwrap_or(false))
            })?,
        )?;
        world_api.set(
            "set_group_active",
            lua.create_function(|lua, (tag, active): (String, bool)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let matching: Vec<EntityId> = br
                        .entity_tags
                        .iter()
                        .filter(|(_, tags)| tags.iter().any(|t| t == &tag))
                        .map(|(&id, _)| id)
                        .collect();
                    for id in matching {
                        br.active.insert(id, active);
                    }
                    br.commands
                        .push(ScriptCommand::SetGroupActive { tag, active });
                }
                Ok(())
            })?,
        )?;
        world_api.set(
            "get_tags",
            lua.create_function(|lua, eid: u64| -> LuaResult<Table> {
                let tbl = lua.create_table()?;
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    if let Some(tags) = b.borrow().entity_tags.get(&EntityId(eid)) {
                        for (i, t) in tags.iter().enumerate() {
                            tbl.set(i + 1, t.as_str())?;
                        }
                    }
                }
                Ok(tbl)
            })?,
        )?;
        world_api.set(
            "add_tag",
            lua.create_function(|lua, (eid, tag): (u64, String)| -> LuaResult<()> {
                if !tag.trim().is_empty() {
                    if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                        let mut br = b.borrow_mut();
                        let entry = br.entity_tags.entry(EntityId(eid)).or_default();
                        if !entry.iter().any(|t| t == &tag) {
                            entry.push(tag.clone());
                        }
                        br.commands.push(ScriptCommand::AddTag {
                            entity: EntityId(eid),
                            tag,
                        });
                    }
                }
                Ok(())
            })?,
        )?;
        world_api.set(
            "remove_tag",
            lua.create_function(|lua, (eid, tag): (u64, String)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    if let Some(tags) = br.entity_tags.get_mut(&EntityId(eid)) {
                        tags.retain(|t| t != &tag);
                    }
                    br.commands.push(ScriptCommand::RemoveTag {
                        entity: EntityId(eid),
                        tag,
                    });
                }
                Ok(())
            })?,
        )?;
        world_api.set(
            "get_parent",
            lua.create_function(|lua, eid: u64| -> LuaResult<Option<u64>> {
                Ok(lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .and_then(|b| b.borrow().parents.get(&EntityId(eid)).copied().flatten())
                    .map(|p| p.0))
            })?,
        )?;
        world_api.set(
            "get_children",
            lua.create_function(|lua, eid: u64| -> LuaResult<Table> {
                let tbl = lua.create_table()?;
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    if let Some(ch) = b.borrow().children.get(&EntityId(eid)) {
                        for (i, &c) in ch.iter().enumerate() {
                            tbl.set(i + 1, c.0)?;
                        }
                    }
                }
                Ok(tbl)
            })?,
        )?;
        world_api.set(
            "set_parent",
            lua.create_function(|lua, (eid, parent_opt): (u64, Option<u64>)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    br.parents.insert(EntityId(eid), parent_opt.map(EntityId));
                    br.commands.push(ScriptCommand::SetParent {
                        entity: EntityId(eid),
                        parent: parent_opt.map(EntityId),
                    });
                }
                Ok(())
            })?,
        )?;
        world_api.set(
            "get_custom",
            lua.create_function(|lua, (eid, key): (u64, String)| -> LuaResult<Value> {
                let val_opt = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .and_then(|b| {
                        b.borrow()
                            .custom_data
                            .get(&EntityId(eid))
                            .and_then(|m| m.get(&key).cloned())
                    });
                match val_opt {
                    Some(v) => lua.to_value(&v),
                    None => Ok(Value::Nil),
                }
            })?,
        )?;
        world_api.set(
            "set_custom",
            lua.create_function(|lua, (eid, key, val): (u64, String, Value)| -> LuaResult<()> {
                let json_opt = if matches!(val, Value::Nil) {
                    None
                } else {
                    Some(lua.from_value::<serde_json::Value>(val)?)
                };
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let map = br.custom_data.entry(EntityId(eid)).or_default();
                    if let Some(ref v) = json_opt {
                        map.insert(key.clone(), v.clone());
                    } else {
                        map.remove(&key);
                    }
                    br.commands.push(ScriptCommand::SetCustomData {
                        entity: EntityId(eid),
                        key,
                        value: json_opt,
                    });
                }
                Ok(())
            })?,
        )?;
        world_api.set(
            "spawn_prefab",
            lua.create_function(
                |lua, (uri, overrides_opt): (String, Option<Table>)| -> LuaResult<()> {
                    let mut pos = None;
                    let mut rot_deg = None;
                    let mut scale = None;
                    let mut name = None;
                    let mut ttl = None;
                    if let Some(ov) = overrides_opt {
                        if let Ok(v) = ov.get::<Value>("pos") {
                            if !matches!(v, Value::Nil) {
                                pos = Some(parse_vec3(&v)?);
                            }
                        }
                        if let Ok(v) = ov.get::<Value>("rot_deg") {
                            if !matches!(v, Value::Nil) {
                                rot_deg = Some(parse_vec3(&v)?);
                            }
                        }
                        if let Ok(v) = ov.get::<Value>("scale") {
                            if !matches!(v, Value::Nil) {
                                scale = Some(parse_vec3(&v)?);
                            }
                        }
                        if let Ok(n) = ov.get::<String>("name") {
                            name = Some(n);
                        }
                        if let Ok(t) = ov.get::<f32>("ttl") {
                            if t.is_finite() && t > 0.0 {
                                ttl = Some(t);
                            }
                        }
                    }
                    if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                        b.borrow_mut().commands.push(ScriptCommand::SpawnPrefab {
                            uri,
                            pos,
                            rot_deg,
                            scale,
                            name,
                            ttl,
                        });
                    }
                    Ok(())
                },
            )?,
        )?;
        world_api.set(
            "spawn_entity",
            lua.create_function(
                |lua, (bp_tbl, ttl_opt): (Table, Option<f32>)| -> LuaResult<()> {
                    let json_val: serde_json::Value = lua.from_value(Value::Table(bp_tbl))?;
                    let bp: EntityBlueprint = serde_json::from_value(json_val).map_err(|e| {
                        mlua::Error::runtime(format!("Invalid spawn_entity blueprint: {e}"))
                    })?;
                    let ttl = ttl_opt.filter(|t| t.is_finite() && *t > 0.0);
                    if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                        b.borrow_mut()
                            .commands
                            .push(ScriptCommand::SpawnBlueprint { blueprint: bp, ttl });
                    }
                    Ok(())
                },
            )?,
        )?;
        world_api.set(
            "overlap_sphere",
            lua.create_function(
                |lua, (center_v, radius, exclude_opt): (Value, f32, Option<u64>)| -> LuaResult<Table> {
                    let c = Vec3::from(parse_vec3(&center_v)?);
                    let r2 = finite_f32(radius, 0.0).max(0.0).powi(2);
                    let out = lua.create_table()?;
                    if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                        let br = b.borrow();
                        let mut hits: Vec<u64> = br
                            .positions
                            .iter()
                            .filter(|&(&id, &p)| {
                                Some(id.0) != exclude_opt
                                    && br.active.get(&id).copied().unwrap_or(false)
                                    && Vec3::from(p).distance_squared(c) <= r2
                            })
                            .map(|(&id, _)| id.0)
                            .collect();
                        hits.sort_unstable();
                        for (i, id) in hits.into_iter().enumerate() {
                            out.set(i + 1, id)?;
                        }
                    }
                    Ok(out)
                },
            )?,
        )?;
        world_api.set(
            "raycast",
            lua.create_function(
                |lua, (origin_v, dir_v, max_dist): (Value, Value, f32)| -> LuaResult<Value> {
                    let orig = Vec3::from(parse_vec3(&origin_v)?);
                    let dir_raw = Vec3::from(parse_vec3(&dir_v)?);
                    if dir_raw.length_squared() < 1e-8 {
                        return Ok(Value::Nil);
                    }
                    let dir = dir_raw.normalize();
                    let max_d = finite_f32(max_dist, 100.0).clamp(0.01, 500.0);
                    let hit = lua
                        .app_data_ref::<RefCell<FrameBridge>>()
                        .and_then(|b| {
                            let br = b.borrow();
                            let mut best_t = max_d;
                            let mut best: Option<(Option<u64>, Vec3, Vec3, f32)> = None;
                            // 1. Check active entity bounding spheres (radius ~0.65 * max_scale)
                            for (&id, &pos) in &br.positions {
                                if !br.active.get(&id).copied().unwrap_or(false) {
                                    continue;
                                }
                                let sc = br.scales.get(&id).copied().unwrap_or([1.0; 3]);
                                let rad = 0.65 * sc[0].abs().max(sc[1].abs()).max(sc[2].abs()).max(0.15);
                                let oc = orig - Vec3::from(pos);
                                let b_dot = oc.dot(dir);
                                if b_dot > rad || -b_dot - rad >= best_t {
                                    continue;
                                }
                                let c_val = oc.dot(oc) - rad * rad;
                                let disc = b_dot * b_dot - c_val;
                                if disc >= 0.0 {
                                    let t = -b_dot - disc.sqrt();
                                    if t > 0.01 && t < best_t {
                                        let hp = orig + dir * t;
                                        let hn = (hp - Vec3::from(pos)).normalize_or_zero();
                                        best_t = t;
                                        best = Some((Some(id.0), hp, hn, t));
                                    }
                                }
                            }
                            // 2. Raymarch active terrains (coarse-to-fine)
                            for (tid, mat, tc) in &br.terrains {
                                let steps = 64;
                                let step_len = best_t / steps as f32;
                                let mut prev_diff = f32::INFINITY;
                                for s in 1..=steps {
                                    let t = s as f32 * step_len;
                                    let wp = orig + dir * t;
                                    let sample = tc.sample_world(*mat, wp.x, wp.z);
                                    let diff = wp.y - sample.pos[1];
                                    if diff <= 0.0 && prev_diff > 0.0 {
                                        best_t = t;
                                        best = Some((
                                            Some(tid.0),
                                            wp,
                                            Vec3::from(sample.normal).normalize_or_zero(),
                                            t,
                                        ));
                                        break;
                                    }
                                    prev_diff = diff;
                                }
                            }
                            best
                        });
                    let Some((eid, hp, hn, dist)) = hit else {
                        return Ok(Value::Nil);
                    };
                    let tbl = lua.create_table()?;
                    if let Some(id) = eid {
                        tbl.set("entity", id)?;
                    }
                    tbl.set("pos", vec3_to_table(lua, hp.to_array())?)?;
                    tbl.set("normal", vec3_to_table(lua, hn.to_array())?)?;
                    tbl.set("distance", dist)?;
                    Ok(Value::Table(tbl))
                },
            )?,
        )?;
    }

    // ── 2. Expand ctx.input ──
    if let Ok(input_api) = ctx.get::<Table>("input") {
        input_api.set(
            "just_released",
            lua.create_function(|lua, key: String| -> LuaResult<bool> {
                let norm = key.to_ascii_lowercase();
                Ok(lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| b.borrow().keys_just_released.contains(&norm))
                    .unwrap_or(false))
            })?,
        )?;
        input_api.set(
            "is_action_pressed",
            lua.create_function(|lua, action: String| -> LuaResult<bool> {
                Ok(lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| {
                        let br = b.borrow();
                        br.input_actions.is_any_active(&action, &br.keys_pressed)
                    })
                    .unwrap_or(false))
            })?,
        )?;
        input_api.set(
            "action_just_pressed",
            lua.create_function(|lua, action: String| -> LuaResult<bool> {
                Ok(lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| {
                        let br = b.borrow();
                        br.input_actions
                            .is_any_active(&action, &br.keys_just_pressed)
                    })
                    .unwrap_or(false))
            })?,
        )?;
        input_api.set(
            "action_axis",
            lua.create_function(|lua, (neg, pos): (String, String)| -> LuaResult<f32> {
                let val = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| {
                        let br = b.borrow();
                        let n = if br.input_actions.is_any_active(&neg, &br.keys_pressed) {
                            1.0
                        } else {
                            0.0
                        };
                        let p = if br.input_actions.is_any_active(&pos, &br.keys_pressed) {
                            1.0
                        } else {
                            0.0
                        };
                        p - n
                    })
                    .unwrap_or(0.0);
                Ok(val)
            })?,
        )?;
        input_api.set(
            "mouse_pos",
            lua.create_function(|lua, ()| -> LuaResult<Table> {
                let p = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| b.borrow().mouse_pos)
                    .unwrap_or([0.0, 0.0]);
                vec2_to_table(lua, p)
            })?,
        )?;
        input_api.set(
            "mouse_delta",
            lua.create_function(|lua, ()| -> LuaResult<Table> {
                let d = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| b.borrow().mouse_delta)
                    .unwrap_or([0.0, 0.0]);
                vec2_to_table(lua, d)
            })?,
        )?;
        input_api.set(
            "mouse_wheel",
            lua.create_function(|lua, ()| -> LuaResult<f32> {
                Ok(lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| b.borrow().mouse_wheel)
                    .unwrap_or(0.0))
            })?,
        )?;
        input_api.set(
            "mouse_pressed",
            lua.create_function(|lua, btn: Value| -> LuaResult<bool> {
                let Some(idx) = parse_mouse_button(btn) else {
                    return Ok(false);
                };
                Ok(lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| b.borrow().mouse_pressed[idx])
                    .unwrap_or(false))
            })?,
        )?;
        input_api.set(
            "mouse_just_pressed",
            lua.create_function(|lua, btn: Value| -> LuaResult<bool> {
                let Some(idx) = parse_mouse_button(btn) else {
                    return Ok(false);
                };
                Ok(lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| b.borrow().mouse_just_pressed[idx])
                    .unwrap_or(false))
            })?,
        )?;
        input_api.set(
            "set_cursor_locked",
            lua.create_function(|lua, locked: bool| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut()
                        .commands
                        .push(ScriptCommand::SetCursorLocked(locked));
                }
                Ok(())
            })?,
        )?;
        input_api.set(
            "screen_to_world_ray",
            lua.create_function(|lua, (sx, sy): (f32, f32)| -> LuaResult<Table> {
                let (eye, target, fov, vp) = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| {
                        let br = b.borrow();
                        (
                            br.camera_eye,
                            br.camera_target,
                            br.camera_fov_deg,
                            br.viewport_size,
                        )
                    })
                    .unwrap_or(([0.0, 2.0, 6.0], [0.0; 3], 45.0, [640, 360]));
                let vp_mat = compute_view_proj(eye, target, fov, vp[0], vp[1]);
                let inv = vp_mat.inverse();
                let ndc_x = (sx / vp[0].max(1) as f32) * 2.0 - 1.0;
                let ndc_y = 1.0 - (sy / vp[1].max(1) as f32) * 2.0;
                let near_h = inv * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
                let far_h = inv * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
                let near_p = if near_h.w.abs() > 1e-6 {
                    near_h.truncate() / near_h.w
                } else {
                    Vec3::from(eye)
                };
                let far_p = if far_h.w.abs() > 1e-6 {
                    far_h.truncate() / far_h.w
                } else {
                    Vec3::from(target)
                };
                let dir = (far_p - near_p).normalize_or_zero();
                let res = lua.create_table()?;
                res.set("origin", vec3_to_table(lua, near_p.to_array())?)?;
                res.set("dir", vec3_to_table(lua, dir.to_array())?)?;
                Ok(res)
            })?,
        )?;
        attach_enhanced_input_player_methods(lua, &input_api, 0)?;
        input_api.set(
            "player",
            lua.create_function(|lua, idx: u8| -> LuaResult<Table> {
                let tbl = lua.create_table()?;
                attach_enhanced_input_player_methods(lua, &tbl, idx)?;
                Ok(tbl)
            })?,
        )?;
    }

    // ── 3. ctx.camera ──
    let camera_api = lua.create_table()?;
    camera_api.set(
        "get_pos",
        lua.create_function(|lua, ()| -> LuaResult<Table> {
            let eye = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| b.borrow().camera_eye)
                .unwrap_or([0.0, 2.0, 6.0]);
            vec3_to_table(lua, eye)
        })?,
    )?;
    camera_api.set(
        "set_pose",
        lua.create_function(
            |lua, (pos_v, rot_opt, ent_opt): (Value, Option<Value>, Option<u64>)| -> LuaResult<()> {
                let pos = parse_vec3(&pos_v)?;
                let rot_deg = match rot_opt {
                    Some(Value::Nil) | None => None,
                    Some(v) => Some(parse_vec3(&v)?),
                };
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    br.camera_eye = pos;
                    br.commands
                        .push(ScriptCommand::CameraAction(ScriptCameraAction::SetPose {
                            entity: ent_opt.map(EntityId),
                            pos,
                            rot_deg,
                        }));
                }
                Ok(())
            },
        )?,
    )?;
    camera_api.set(
        "look_at",
        lua.create_function(|lua, (target_v, ent_opt): (Value, Option<u64>)| -> LuaResult<()> {
            let target = parse_vec3(&target_v)?;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                br.camera_target = target;
                br.commands
                    .push(ScriptCommand::CameraAction(ScriptCameraAction::LookAt {
                        entity: ent_opt.map(EntityId),
                        target,
                    }));
            }
            Ok(())
        })?,
    )?;
    camera_api.set(
        "set_fov",
        lua.create_function(|lua, (fov_deg, ent_opt): (f32, Option<u64>)| -> LuaResult<()> {
            let fov = finite_f32(fov_deg, 45.0).clamp(15.0, 120.0);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                br.camera_fov_deg = fov;
                br.commands
                    .push(ScriptCommand::CameraAction(ScriptCameraAction::SetFov {
                        entity: ent_opt.map(EntityId),
                        fov_deg: fov,
                    }));
            }
            Ok(())
        })?,
    )?;
    camera_api.set(
        "set_active",
        lua.create_function(|lua, eid: u64| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::CameraAction(ScriptCameraAction::SetActive {
                        entity: EntityId(eid),
                    }));
            }
            Ok(())
        })?,
    )?;
    camera_api.set(
        "shake",
        lua.create_function(
            |lua, (amplitude, duration, freq_opt): (f32, f32, Option<f32>)| -> LuaResult<()> {
                let amp = finite_f32(amplitude, 0.15).clamp(0.0, 5.0);
                let dur = finite_f32(duration, 0.25).clamp(0.0, 10.0);
                let freq = finite_f32(freq_opt.unwrap_or(24.0), 24.0).clamp(1.0, 120.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut()
                        .commands
                        .push(ScriptCommand::CameraAction(ScriptCameraAction::Shake {
                            amplitude: amp,
                            duration: dur,
                            frequency: freq,
                        }));
                }
                Ok(())
            },
        )?,
    )?;
    camera_api.set(
        "world_to_screen",
        lua.create_function(|lua, pos_v: Value| -> LuaResult<Value> {
            let wp = Vec3::from(parse_vec3(&pos_v)?);
            let (eye, target, fov, vp) = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| {
                    let br = b.borrow();
                    (
                        br.camera_eye,
                        br.camera_target,
                        br.camera_fov_deg,
                        br.viewport_size,
                    )
                })
                .unwrap_or(([0.0, 2.0, 6.0], [0.0; 3], 45.0, [640, 360]));
            let clip = compute_view_proj(eye, target, fov, vp[0], vp[1]) * Vec4::new(wp.x, wp.y, wp.z, 1.0);
            if clip.w <= 1e-4 {
                return Ok(Value::Nil);
            }
            let ndc = clip.truncate() / clip.w;
            let sx = (ndc.x * 0.5 + 0.5) * vp[0].max(1) as f32;
            let sy = (0.5 - ndc.y * 0.5) * vp[1].max(1) as f32;
            Ok(Value::Table(vec2_to_table(lua, [sx, sy])?))
        })?,
    )?;
    camera_api.set(
        "set_virtual_priority",
        lua.create_function(|lua, (eid, priority): (u64, i32)| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::CameraAction(
                    crate::commands::ScriptCameraAction::SetVirtualPriority {
                        entity: EntityId(eid),
                        priority,
                    },
                ));
            }
            Ok(())
        })?,
    )?;
    camera_api.set(
        "blend_to",
        lua.create_function(
            |lua, (eid, duration_opt, ease_opt): (u64, Option<f32>, Option<String>)| -> LuaResult<()> {
                let dur = finite_f32(duration_opt.unwrap_or(0.65), 0.65).clamp(0.0, 20.0);
                let easing = ease_opt.unwrap_or_else(|| "ease_in_out".into());
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::CameraAction(
                        crate::commands::ScriptCameraAction::BlendTo {
                            entity: EntityId(eid),
                            duration: dur,
                            easing,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;
    camera_api.set(
        "add_trauma",
        lua.create_function(|lua, amount: f32| -> LuaResult<()> {
            let amt = finite_f32(amount, 0.25).clamp(0.0, 1.0);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::CameraAction(
                    crate::commands::ScriptCameraAction::AddTrauma { amount: amt },
                ));
            }
            Ok(())
        })?,
    )?;
    camera_api.set(
        "set_dolly",
        lua.create_function(|lua, (eid, path_t): (u64, f32)| -> LuaResult<()> {
            let t = finite_f32(path_t, 0.0).clamp(0.0, 1.0);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::CameraAction(
                    crate::commands::ScriptCameraAction::SetDolly {
                        entity: EntityId(eid),
                        path_t: t,
                    },
                ));
            }
            Ok(())
        })?,
    )?;
    ctx.set("camera", camera_api)?;

    // ── 3b. ctx.sequence (Multi-Track Level Sequencer SDK) ──
    let seq_api = lua.create_table()?;
    seq_api.set(
        "play",
        lua.create_function(|lua, eid: u64| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::SequenceAction(
                    crate::commands::ScriptSequenceAction::Play {
                        entity: EntityId(eid),
                    },
                ));
            }
            Ok(())
        })?,
    )?;
    seq_api.set(
        "pause",
        lua.create_function(|lua, eid: u64| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::SequenceAction(
                    crate::commands::ScriptSequenceAction::Pause {
                        entity: EntityId(eid),
                    },
                ));
            }
            Ok(())
        })?,
    )?;
    seq_api.set(
        "stop",
        lua.create_function(|lua, eid: u64| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::SequenceAction(
                    crate::commands::ScriptSequenceAction::Stop {
                        entity: EntityId(eid),
                    },
                ));
            }
            Ok(())
        })?,
    )?;
    seq_api.set(
        "seek",
        lua.create_function(|lua, (eid, time): (u64, f32)| -> LuaResult<()> {
            let t = finite_f32(time, 0.0).max(0.0);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::SequenceAction(
                    crate::commands::ScriptSequenceAction::Seek {
                        entity: EntityId(eid),
                        time: t,
                    },
                ));
            }
            Ok(())
        })?,
    )?;
    seq_api.set(
        "is_playing",
        lua.create_function(|lua, eid: u64| -> LuaResult<bool> {
            let playing = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().sequencer_states.get(&EntityId(eid)).map(|&(p, _)| p))
                .unwrap_or(false);
            Ok(playing)
        })?,
    )?;
    seq_api.set(
        "time",
        lua.create_function(|lua, eid: u64| -> LuaResult<f32> {
            let t = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().sequencer_states.get(&EntityId(eid)).map(|&(_, t)| t))
                .unwrap_or(0.0);
            Ok(t)
        })?,
    )?;
    ctx.set("sequence", seq_api)?;

    // ── 4. ctx.ui (Headless Pixel-Art Retained UI SDK) ──
    let ui_api = lua.create_table()?;
    ui_api.set(
        "set_text",
        lua.create_function(
            |lua, (node_id, text, canvas_opt): (String, String, Option<u64>)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::UiSetText {
                        canvas_entity: canvas_opt.map(EntityId),
                        node_id,
                        text,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    ui_api.set(
        "set_visible",
        lua.create_function(
            |lua, (node_id, visible, canvas_opt): (String, bool, Option<u64>)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::UiSetVisible {
                        canvas_entity: canvas_opt.map(EntityId),
                        node_id,
                        visible,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    ui_api.set(
        "set_progress",
        lua.create_function(
            |lua, (node_id, value, canvas_opt): (String, f32, Option<u64>)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::UiSetProgress {
                        canvas_entity: canvas_opt.map(EntityId),
                        node_id,
                        value: finite_f32(value, 0.0).clamp(0.0, 1.0),
                    });
                }
                Ok(())
            },
        )?,
    )?;
    ui_api.set(
        "set_color",
        lua.create_function(
            |lua, (node_id, cols, canvas_opt): (String, Table, Option<u64>)| -> LuaResult<()> {
                let bg_color = cols.get::<Value>("bg").ok().and_then(|v| parse_rgba(&v));
                let text_color = cols.get::<Value>("text").ok().and_then(|v| parse_rgba(&v));
                let fill_color = cols.get::<Value>("fill").ok().and_then(|v| parse_rgba(&v));
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::UiSetColor {
                        canvas_entity: canvas_opt.map(EntityId),
                        node_id,
                        bg_color,
                        text_color,
                        fill_color,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    ui_api.set(
        "create_node",
        lua.create_function(
            |lua, (parent_opt, spec, canvas_opt): (Option<String>, Table, Option<u64>)| -> LuaResult<()> {
                let node = parse_ui_node_from_lua(lua, &spec)?;
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::UiCreateNode {
                        canvas_entity: canvas_opt.map(EntityId),
                        parent_id: parent_opt,
                        node,
                    });
                }
                Ok(())
            },
        )?,
    )?;
    ui_api.set(
        "remove_node",
        lua.create_function(|lua, (node_id, canvas_opt): (String, Option<u64>)| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::UiRemoveNode {
                    canvas_entity: canvas_opt.map(EntityId),
                    node_id,
                });
            }
            Ok(())
        })?,
    )?;
    ui_api.set(
        "was_clicked",
        lua.create_function(|lua, node_id: String| -> LuaResult<bool> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| b.borrow().clicked_ui_nodes.iter().any(|n| n == &node_id))
                .unwrap_or(false))
        })?,
    )?;
    ui_api.set(
        "inspect",
        lua.create_function(|lua, canvas_opt: Option<u64>| -> LuaResult<Value> {
            let summary = lua.app_data_ref::<RefCell<FrameBridge>>().and_then(|b| {
                let br = b.borrow();
                let canvas = match canvas_opt {
                    Some(id) => br.ui_canvases.get(&EntityId(id)),
                    None => br.ui_canvases.values().next(),
                }?;
                Some(canvas.inspect_summary())
            });
            match summary {
                Some(v) => lua.to_value(&v),
                None => Ok(Value::Nil),
            }
        })?,
    )?;
    ctx.set("ui", ui_api)?;

    // ── 5. ctx.scene (Runtime Scene Transitions preserving Autoloads & game_state) ──
    let scene_api = lua.create_table()?;
    scene_api.set(
        "load",
        lua.create_function(|lua, uri: String| -> LuaResult<()> {
            if !uri.trim().is_empty() {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut()
                        .commands
                        .push(ScriptCommand::SceneAction(ScriptSceneAction::Load { uri }));
                }
            }
            Ok(())
        })?,
    )?;
    scene_api.set(
        "reload",
        lua.create_function(|lua, ()| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::SceneAction(ScriptSceneAction::Reload));
            }
            Ok(())
        })?,
    )?;
    scene_api.set(
        "current",
        lua.create_function(|lua, ()| -> LuaResult<String> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| b.borrow().current_scene_uri.clone())
                .unwrap_or_default())
        })?,
    )?;
    ctx.set("scene", scene_api)?;

    // ── 6. ctx.storage (Sandboxed user:// Save Persistence via VFS) ──
    let storage_api = lua.create_table()?;
    storage_api.set(
        "save_json",
        lua.create_function(|lua, (key, val): (String, Value)| -> LuaResult<bool> {
            let json_val: serde_json::Value = lua.from_value(val)?;
            let text = serde_json::to_string_pretty(&json_val)
                .map_err(|e| mlua::Error::runtime(format!("storage.save_json serialize: {e}")))?;
            let vfs = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().vfs.clone());
            let Some(vfs) = vfs else {
                return Ok(false);
            };
            let uri = if key.starts_with("user://") {
                key
            } else {
                format!("user://{key}")
            };
            Ok(vfs.write_user_bytes(&uri, text.as_bytes()).is_ok())
        })?,
    )?;
    storage_api.set(
        "load_json",
        lua.create_function(|lua, key: String| -> LuaResult<Value> {
            let vfs = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().vfs.clone());
            let Some(vfs) = vfs else {
                return Ok(Value::Nil);
            };
            let uri = if key.starts_with("user://") {
                key
            } else {
                format!("user://{key}")
            };
            let Ok(bytes) = vfs.read_user_bytes(&uri) else {
                return Ok(Value::Nil);
            };
            let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
                return Ok(Value::Nil);
            };
            lua.to_value(&val)
        })?,
    )?;
    storage_api.set(
        "exists",
        lua.create_function(|lua, key: String| -> LuaResult<bool> {
            let vfs = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().vfs.clone());
            let Some(vfs) = vfs else {
                return Ok(false);
            };
            let uri = if key.starts_with("user://") {
                key
            } else {
                format!("user://{key}")
            };
            Ok(vfs.exists_user(&uri))
        })?,
    )?;
    storage_api.set(
        "delete",
        lua.create_function(|lua, key: String| -> LuaResult<bool> {
            let vfs = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().vfs.clone());
            let Some(vfs) = vfs else {
                return Ok(false);
            };
            let uri = if key.starts_with("user://") {
                key
            } else {
                format!("user://{key}")
            };
            Ok(vfs.delete_user(&uri).is_ok())
        })?,
    )?;
    storage_api.set(
        "list",
        lua.create_function(|lua, prefix_opt: Option<String>| -> LuaResult<Table> {
            let tbl = lua.create_table()?;
            let vfs = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().vfs.clone());
            if let Some(vfs) = vfs {
                let pref = prefix_opt.unwrap_or_default();
                let uri = if pref.starts_with("user://") {
                    pref
                } else {
                    format!("user://{pref}")
                };
                for (i, item) in vfs.list_user(&uri).into_iter().enumerate() {
                    tbl.set(i + 1, item)?;
                }
            }
            Ok(tbl)
        })?,
    )?;
    ctx.set("storage", storage_api)?;

    // ── 7. ctx.data (Read-only res:// JSON/RON Data Tables via VFS) ──
    let data_api = lua.create_table()?;
    data_api.set(
        "load_json",
        lua.create_function(|lua, uri: String| -> LuaResult<Value> {
            let vfs = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().vfs.clone());
            let Some(vfs) = vfs else {
                return Ok(Value::Nil);
            };
            let Ok(text) = vfs.read_res_string(&uri) else {
                return Ok(Value::Nil);
            };
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
                return Ok(Value::Nil);
            };
            lua.to_value(&val)
        })?,
    )?;
    data_api.set(
        "load_ron",
        lua.create_function(|lua, uri: String| -> LuaResult<Value> {
            let vfs = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().vfs.clone());
            let Some(vfs) = vfs else {
                return Ok(Value::Nil);
            };
            let Ok(text) = vfs.read_res_string(&uri) else {
                return Ok(Value::Nil);
            };
            let Ok(val) = ron::from_str::<serde_json::Value>(&text) else {
                return Ok(Value::Nil);
            };
            lua.to_value(&val)
        })?,
    )?;
    ctx.set("data", data_api)?;

    // ── 8. ctx.bus (Global Topic Pub/Sub) ──
    let bus_api = lua.create_table()?;
    bus_api.set(
        "emit",
        lua.create_function(|lua, (topic, payload_opt): (String, Option<Value>)| -> LuaResult<()> {
            if topic.trim().is_empty() {
                return Ok(());
            }
            let payload = match payload_opt {
                Some(v) if !matches!(v, Value::Nil) => {
                    lua.from_value::<serde_json::Value>(v).unwrap_or(serde_json::Value::Null)
                }
                _ => serde_json::Value::Null,
            };
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::BusEmit(ScriptBusEvent { topic, payload }));
            }
            Ok(())
        })?,
    )?;
    bus_api.set(
        "on",
        lua.create_function(|lua, (topic, func): (String, Function)| -> LuaResult<u64> {
            let key = lua.create_registry_value(func)?;
            let handle = if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                let id = br.next_bus_handle;
                br.next_bus_handle = br.next_bus_handle.saturating_add(1);
                let persist = br.is_autoload_context;
                br.new_bus_listeners.push((id, topic, key, persist));
                id
            } else {
                0
            };
            Ok(handle)
        })?,
    )?;
    bus_api.set(
        "off",
        lua.create_function(|lua, handle: u64| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().removed_bus_listeners.push(handle);
            }
            Ok(())
        })?,
    )?;
    ctx.set("bus", bus_api)?;

    // ── 9. ctx.timer (General Behavior Timers) ──
    let timer_api = lua.create_table()?;
    timer_api.set(
        "after",
        lua.create_function(|lua, (delay, func): (f32, Function)| -> LuaResult<u64> {
            let key = lua.create_registry_value(func)?;
            let d = finite_f32(delay, 0.0).max(0.0);
            let id = if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                let tid = br.next_timer_id;
                let owner = br.current_owner;
                br.next_timer_id = br.next_timer_id.saturating_add(1);
                br.new_timers.push((tid, owner, d, None, key));
                tid
            } else {
                0
            };
            Ok(id)
        })?,
    )?;
    timer_api.set(
        "every",
        lua.create_function(|lua, (interval, func): (f32, Function)| -> LuaResult<u64> {
            let key = lua.create_registry_value(func)?;
            let iv = finite_f32(interval, 0.1).max(0.016);
            let id = if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                let tid = br.next_timer_id;
                let owner = br.current_owner;
                br.next_timer_id = br.next_timer_id.saturating_add(1);
                br.new_timers.push((tid, owner, iv, Some(iv), key));
                tid
            } else {
                0
            };
            Ok(id)
        })?,
    )?;
    timer_api.set(
        "cancel",
        lua.create_function(|lua, id: u64| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().cancelled_timers.push(id);
            }
            Ok(())
        })?,
    )?;
    ctx.set("timer", timer_api)?;

    // ── 10. Expand ctx.gas ──
    if let Ok(gas_api) = ctx.get::<Table>("gas") {
        gas_api.set(
            "grant_ability",
            lua.create_function(|lua, (eid, ability_tbl): (u64, Table)| -> LuaResult<()> {
                let json_val: serde_json::Value = lua.from_value(Value::Table(ability_tbl))?;
                let ability: AbilityDef = serde_json::from_value(json_val).map_err(|e| {
                    mlua::Error::runtime(format!("Invalid AbilityDef in grant_ability: {e}"))
                })?;
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    if let Some(asc) = br.ascs.get_mut(&EntityId(eid)) {
                        asc.grant_ability(ability.clone());
                    }
                    br.commands.push(ScriptCommand::GrantAbility {
                        entity: EntityId(eid),
                        ability,
                    });
                }
                Ok(())
            })?,
        )?;
        gas_api.set(
            "revoke_ability",
            lua.create_function(|lua, (eid, ability_id): (u64, String)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    if let Some(asc) = br.ascs.get_mut(&EntityId(eid)) {
                        asc.granted_abilities.retain(|a| a.def.id != ability_id);
                    }
                    br.commands.push(ScriptCommand::RevokeAbility {
                        entity: EntityId(eid),
                        ability_id,
                    });
                }
                Ok(())
            })?,
        )?;
        gas_api.set(
            "set_base_attr",
            lua.create_function(|lua, (eid, attr, val): (u64, String, f32)| -> LuaResult<()> {
                let v = finite_f32(val, 0.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    if let Some(asc) = br.ascs.get_mut(&EntityId(eid)) {
                        asc.attributes.set_base(&attr, v);
                    }
                    br.commands.push(ScriptCommand::SetBaseAttr {
                        entity: EntityId(eid),
                        attr,
                        value: v,
                    });
                }
                Ok(())
            })?,
        )?;
        gas_api.set(
            "get_cooldown",
            lua.create_function(|lua, (eid, ability_id): (u64, String)| -> LuaResult<f32> {
                let cd = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .and_then(|b| {
                        let br = b.borrow();
                        let asc = br.ascs.get(&EntityId(eid))?;
                        Some(asc.can_activate_ability(&ability_id).cooldown_remaining.max(0.0))
                    })
                    .unwrap_or(0.0);
                Ok(cd)
            })?,
        )?;
        gas_api.set(
            "can_activate",
            lua.create_function(|lua, (eid, ability_id): (u64, String)| -> LuaResult<bool> {
                Ok(lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .and_then(|b| {
                        let br = b.borrow();
                        let asc = br.ascs.get(&EntityId(eid))?;
                        Some(asc.can_activate_ability(&ability_id).can_activate)
                    })
                    .unwrap_or(false))
            })?,
        )?;
        gas_api.set(
            "get_active_tags",
            lua.create_function(|lua, eid: u64| -> LuaResult<Table> {
                let tbl = lua.create_table()?;
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    if let Some(asc) = b.borrow().ascs.get(&EntityId(eid)) {
                        for (i, (tag, _)) in asc.inspect_snapshot().active_tags.into_iter().enumerate() {
                            tbl.set(i + 1, tag)?;
                        }
                    }
                }
                Ok(tbl)
            })?,
        )?;
    }

    // ── 11. Expand ctx.anim ──
    if let Ok(anim_api) = ctx.get::<Table>("anim") {
        anim_api.set(
            "get_bone_pos",
            lua.create_function(|lua, (eid, bone_name): (u64, String)| -> LuaResult<Value> {
                let pos_opt = lua.app_data_ref::<RefCell<FrameBridge>>().and_then(|b| {
                    let br = b.borrow();
                    let sk = br.skeletons.get(&EntityId(eid))?;
                    let idx = sk.rig.bones.iter().position(|bn| bn.name == bone_name)?;
                    sk.world_bones
                        .get(idx)
                        .map(|m| m.transform_point3(Vec3::ZERO).to_array())
                });
                match pos_opt {
                    Some(p) => Ok(Value::Table(vec3_to_table(lua, p)?)),
                    None => Ok(Value::Nil),
                }
            })?,
        )?;
        anim_api.set(
            "get_socket_pos",
            lua.create_function(|lua, (eid, socket_name): (u64, String)| -> LuaResult<Value> {
                let pos_opt = lua.app_data_ref::<RefCell<FrameBridge>>().and_then(|b| {
                    let br = b.borrow();
                    let sk = br.skeletons.get(&EntityId(eid))?;
                    if let Some(sock) = sk.rig.sockets.iter().find(|s| s.name == socket_name) {
                        let bidx = sk
                            .rig
                            .bones
                            .iter()
                            .position(|bn| bn.name == sock.bone_name)
                            .unwrap_or(0);
                        let bone_m = sk
                            .world_bones
                            .get(bidx)
                            .copied()
                            .unwrap_or(Mat4::IDENTITY);
                        let local = Mat4::from_translation(Vec3::from(sock.local_pos));
                        return Some((bone_m * local).transform_point3(Vec3::ZERO).to_array());
                    }
                    let idx = sk.rig.bones.iter().position(|bn| bn.name == socket_name)?;
                    sk.world_bones
                        .get(idx)
                        .map(|m| m.transform_point3(Vec3::ZERO).to_array())
                });
                match pos_opt {
                    Some(p) => Ok(Value::Table(vec3_to_table(lua, p)?)),
                    None => Ok(Value::Nil),
                }
            })?,
        )?;
        anim_api.set(
            "attach_to_socket",
            lua.create_function(
                |lua, (eid, target_skel, socket_name): (u64, u64, String)| -> LuaResult<()> {
                    if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                        b.borrow_mut().commands.push(ScriptCommand::AnimAttachSocket {
                            entity: EntityId(eid),
                            target_skeleton: EntityId(target_skel),
                            socket_name,
                        });
                    }
                    Ok(())
                },
            )?,
        )?;
        anim_api.set(
            "detach_socket",
            lua.create_function(|lua, eid: u64| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut()
                        .commands
                        .push(ScriptCommand::AnimDetachSocket {
                            entity: EntityId(eid),
                        });
                }
                Ok(())
            })?,
        )?;
    }

    // ── 12. Expand ctx.audio (`play_file`, `stop_entity`, `stop_playing` alias) ──
    if let Ok(audio_api) = ctx.get::<Table>("audio") {
        audio_api.set(
            "play_file",
            lua.create_function(
                |lua, (path, opts_opt): (String, Option<Table>)| -> LuaResult<u32> {
                    if path.trim().is_empty() {
                        return Ok(0);
                    }
                    let mut entity = None;
                    let mut pos = None;
                    let mut volume = 1.0f32;
                    let mut looping = false;
                    if let Some(opts) = opts_opt {
                        entity = opts.get::<u64>("entity").ok().map(EntityId);
                        if let Ok(v) = opts.get::<Value>("pos") {
                            if !matches!(v, Value::Nil) {
                                pos = Some(parse_vec3(&v)?);
                            }
                        }
                        if let Ok(v) = opts.get::<f32>("volume") {
                            volume = finite_f32(v, 1.0).clamp(0.0, 4.0);
                        }
                        if let Ok(l) = opts.get::<bool>("looping") {
                            looping = l;
                        }
                    }
                    if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                        let mut br = b.borrow_mut();
                        let pid = br.next_audio_playing_id.max(1);
                        br.next_audio_playing_id = pid.saturating_add(1);
                        br.commands.push(ScriptCommand::AudioPlayFile {
                            path,
                            entity,
                            pos,
                            volume,
                            looping,
                            assigned_playing_id: pid,
                        });
                        return Ok(pid);
                    }
                    Ok(0)
                },
            )?,
        )?;
        audio_api.set(
            "stop_entity",
            lua.create_function(|lua, eid: u64| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut()
                        .commands
                        .push(ScriptCommand::AudioStopEntity {
                            entity: EntityId(eid),
                        });
                }
                Ok(())
            })?,
        )?;
        if let Ok(stop_fn) = audio_api.get::<Function>("stop") {
            audio_api.set("stop_playing", stop_fn)?;
        }
    }

    // ── 13. ctx.paint, ctx.sprite, ctx.pcg & ctx.destruct.probe_material ──
    let paint_api = lua.create_table()?;
    paint_api.set(
        "stamp_decal",
        lua.create_function(
            |lua,
             (eid, pos_v, radius, col_v, rough_opt, metal_opt): (
                u64,
                Value,
                f32,
                Value,
                Option<f32>,
                Option<f32>,
            )|
             -> LuaResult<()> {
                let world_pos = parse_vec3(&pos_v)?;
                let color = parse_rgb(&col_v)?;
                let rad = finite_f32(radius, 0.35).clamp(0.02, 20.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut()
                        .commands
                        .push(ScriptCommand::PaintStampDecal(ScriptPaintAction {
                            entity: EntityId(eid),
                            world_pos,
                            radius: rad,
                            color,
                            roughness: rough_opt.map(|r| finite_f32(r, 0.5).clamp(0.0, 1.0)),
                            metallic: metal_opt.map(|m| finite_f32(m, 0.0).clamp(0.0, 1.0)),
                        }));
                }
                Ok(())
            },
        )?,
    )?;
    ctx.set("paint", paint_api)?;

    let sprite_api = lua.create_table()?;
    sprite_api.set(
        "set_frame",
        lua.create_function(|lua, (eid, frame_index): (u64, u32)| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::SpriteSetFrame {
                    entity: EntityId(eid),
                    frame_index,
                });
            }
            Ok(())
        })?,
    )?;
    ctx.set("sprite", sprite_api)?;

    let pcg_api = ctx
        .get::<Table>("pcg")
        .unwrap_or_else(|_| lua.create_table().unwrap());
    pcg_api.set(
        "compile",
        lua.create_function(|lua, eid: u64| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::PcgCompile {
                        entity: EntityId(eid),
                    });
            }
            Ok(())
        })?,
    )?;
    ctx.set("pcg", pcg_api)?;

    if let Ok(destruct_api) = ctx.get::<Table>("destruct") {
        destruct_api.set(
            "probe_material",
            lua.create_function(|lua, (eid, pos_v): (u64, Value)| -> LuaResult<Option<String>> {
                let wp = Vec3::from(parse_vec3(&pos_v)?);
                let mat = lua.app_data_ref::<RefCell<FrameBridge>>().and_then(|b| {
                    let br = b.borrow();
                    let (global, dv) = br.destruct_volumes.get(&EntityId(eid))?;
                    let lp = global.inverse().transform_point3(wp);
                    let vol = dv.volume_cow();
                    let [vx, vy, vz] = vol.local_to_voxel(lp)?;
                    let mat = vol.get(vx, vy, vz);
                    if mat == engine_destruct::VoxelMaterialKind::Empty {
                        return None;
                    }
                    Some(format!("{mat:?}"))
                });
                Ok(mat)
            })?,
        )?;
        destruct_api.set(
            "probe_material_info",
            lua.create_function(|lua, (eid, pos_v): (u64, Value)| -> LuaResult<Option<Table>> {
                let wp = Vec3::from(parse_vec3(&pos_v)?);
                let hit = lua.app_data_ref::<RefCell<FrameBridge>>().and_then(|b| {
                    let br = b.borrow();
                    let (global, dv) = br.destruct_volumes.get(&EntityId(eid))?;
                    let lp = global.inverse().transform_point3(wp);
                    let vol = dv.volume_cow();
                    let [vx, vy, vz] = vol.local_to_voxel(lp)?;
                    let id = vol.get_id(vx, vy, vz);
                    if id == engine_destruct::EMPTY_MATERIAL_ID {
                        return None;
                    }
                    Some((id, vol.material_def(id)))
                });
                let Some((id, def)) = hit else {
                    return Ok(None);
                };
                let t = lua.create_table()?;
                t.set("id", id)?;
                t.set("name", def.name)?;
                t.set("base_kind", format!("{:?}", def.base_kind))?;
                let col = lua.create_table()?;
                col.set(1, def.color[0])?;
                col.set(2, def.color[1])?;
                col.set(3, def.color[2])?;
                t.set("color", col)?;
                let in_col = lua.create_table()?;
                in_col.set(1, def.inner_color[0])?;
                in_col.set(2, def.inner_color[1])?;
                in_col.set(3, def.inner_color[2])?;
                t.set("inner_color", in_col)?;
                t.set("hardness", def.hardness)?;
                t.set("density", def.density)?;
                t.set("flammability", def.flammability)?;
                t.set("conductivity", def.conductivity)?;
                t.set("meltable", def.meltable)?;
                t.set("explosive_radius", def.explosive_radius)?;
                t.set("explosive_power", def.explosive_power)?;
                Ok(Some(t))
            })?,
        )?;
    }

    attach_debug_sdk(lua, ctx, "Luau")?;
    attach_spline_and_curve_sdk(lua, ctx)?;
    attach_vfx_and_contact_sdk(lua, ctx)?;
    attach_wind_sdk(lua, ctx)?;
    attach_water_sdk(lua, ctx)?;
    attach_element_sdk(lua, ctx)?;
    attach_render_ext_sdk(lua, ctx)?;

    Ok(())
}

fn attach_wind_sdk(lua: &Lua, ctx: &Table) -> LuaResult<()> {
    use crate::commands::ScriptWindAction;

    let wind_api = lua.create_table()?;
    wind_api.set(
        "sample",
        lua.create_function(|lua, (x, y, z): (f32, f32, f32)| -> LuaResult<Table> {
            let out = lua.create_table()?;
            let mut vel = glam::Vec3::ZERO;
            let mut turb = 0.0f32;
            let mut gust = 0.0f32;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let br = b.borrow();
                if let Some(ref wf) = br.wind_field {
                    let p = glam::Vec3::new(x, y, z);
                    let g = engine_wind::eval_global_wind(wf, p, br.sim_time);
                    vel = g.vel_vec3();
                    turb = g.turbulence;
                    gust = g.gust;
                    for m in &br.wind_motors {
                        let (mv, mt) = engine_wind::eval_motor_at(m, p, wf.voxel_size, br.sim_time);
                        vel += mv;
                        turb += mt;
                    }
                }
            }
            out.set("vx", vel.x)?;
            out.set("vy", vel.y)?;
            out.set("vz", vel.z)?;
            out.set("speed", vel.length())?;
            out.set("turbulence", turb)?;
            out.set("gust", gust)?;
            Ok(out)
        })?,
    )?;
    wind_api.set(
        "set_global",
        lua.create_function(|lua, (dx, dy, dz, speed): (f32, f32, f32, f32)| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::WindAction(
                    ScriptWindAction::SetGlobal {
                        direction: [dx, dy, dz],
                        speed,
                    },
                ));
            }
            Ok(())
        })?,
    )?;
    wind_api.set(
        "set_guiding_target",
        lua.create_function(
            |lua, (x, y, z, weight): (f32, f32, f32, Option<f32>)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::WindAction(
                        ScriptWindAction::SetGuidingTarget {
                            target: Some([x, y, z]),
                            weight: weight.unwrap_or(0.85),
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;
    wind_api.set(
        "clear_guiding_target",
        lua.create_function(|lua, ()| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::WindAction(
                    ScriptWindAction::SetGuidingTarget {
                        target: None,
                        weight: 0.0,
                    },
                ));
            }
            Ok(())
        })?,
    )?;
    wind_api.set(
        "add_impulse",
        lua.create_function(
            |lua,
             (x, y, z, dx, dy, dz, strength, radius, ttl): (
                f32,
                f32,
                f32,
                f32,
                f32,
                f32,
                f32,
                Option<f32>,
                Option<f32>,
            )|
             -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::WindAction(
                        ScriptWindAction::AddImpulse {
                            pos: [x, y, z],
                            dir: [dx, dy, dz],
                            strength,
                            radius: radius.unwrap_or(3.0),
                            ttl: ttl.unwrap_or(0.45),
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;
    ctx.set("wind", wind_api)?;
    Ok(())
}

fn attach_water_sdk(lua: &Lua, ctx: &Table) -> LuaResult<()> {
    use crate::commands::ScriptWaterAction;

    let water_api = lua.create_table()?;
    water_api.set(
        "inject_wave",
        lua.create_function(
            |lua,
             (x, z, radius, amplitude, dir_x, dir_z): (
                f32,
                f32,
                Option<f32>,
                Option<f32>,
                Option<f32>,
                Option<f32>,
            )|
             -> LuaResult<()> {
                let dir_xz = match (dir_x, dir_z) {
                    (Some(dx), Some(dz)) => Some([dx, dz]),
                    _ => None,
                };
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::WaterAction(
                        ScriptWaterAction::InjectWave {
                            x,
                            z,
                            radius: radius.unwrap_or(1.0),
                            amplitude: amplitude.unwrap_or(0.28),
                            dir_xz,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;
    ctx.set("water", water_api)?;
    Ok(())
}

fn attach_element_sdk(lua: &Lua, ctx: &Table) -> LuaResult<()> {
    use crate::commands::ScriptElementAction;
    use engine_element::{ElementType, WeightClass, resolve_reaction};

    let elem_api = lua.create_table()?;

    elem_api.set(
        "get",
        lua.create_function(|lua, entity_id: u64| -> LuaResult<Table> {
            let tbl = lua.create_table()?;
            let mut found = None;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let br = b.borrow();
                let mut cur = Some(EntityId(entity_id));
                let mut depth = 0;
                while let Some(id) = cur {
                    if depth > 32 {
                        break;
                    }
                    if let Some(el) = br.elementals.get(&id) {
                        found = Some((id, el.clone()));
                        break;
                    }
                    cur = br.parents.get(&id).copied().flatten();
                    depth += 1;
                }
            }
            if let Some((owner_id, el)) = found {
                tbl.set("entity", owner_id.0)?;
                tbl.set("primary", el.primary.as_str())?;
                tbl.set("primary_zh", el.primary.label_zh())?;
                if let Some(sec) = el.secondary {
                    tbl.set("secondary", sec.as_str())?;
                    tbl.set("secondary_zh", sec.label_zh())?;
                }
                if let Some(rem) = el.secondary_remaining_sec {
                    tbl.set("secondary_remaining", rem)?;
                }
                tbl.set("weight", el.weight.as_str())?;
                tbl.set("weight_zh", el.weight.label_zh())?;
                tbl.set("solidified", el.solidified)?;
                tbl.set("combustible", el.combustible)?;
                tbl.set("conductive", el.is_currently_conductive())?;
                tbl.set("burn_level", el.effective_burn_level())?;
                tbl.set("burn_remaining", el.burn_remaining_sec)?;
                tbl.set("burn_duration", el.burn_duration_sec)?;
                tbl.set("flourishing", el.flourishing_remaining_sec > 0.0)?;
                tbl.set("wind_dir", vec3_to_table(lua, el.wind_dir)?)?;
                tbl.set("wind_strength", el.wind_strength)?;
                tbl.set("wind_radius", el.wind_radius)?;
                tbl.set("dip_absorbable", el.dip_absorbable)?;
                tbl.set("wind_carrier", el.wind_carrier)?;
                let dip_el = el.element_for_dip(None);
                tbl.set("can_dip", dip_el != ElementType::Default && el.can_dip_element(dip_el))?;
                tbl.set("consumed", el.consumed)?;
                let rgb = el.primary.color_rgb();
                let c = lua.create_table()?;
                c.set(1, rgb[0])?;
                c.set(2, rgb[1])?;
                c.set(3, rgb[2])?;
                tbl.set("color", c)?;
            } else {
                tbl.set("entity", entity_id)?;
                tbl.set("primary", "default")?;
                tbl.set("primary_zh", "默认")?;
                tbl.set("weight", "heavy")?;
                tbl.set("weight_zh", "重质")?;
                tbl.set("solidified", false)?;
                tbl.set("combustible", false)?;
                tbl.set("conductive", false)?;
                tbl.set("burn_level", 0)?;
                tbl.set("burn_remaining", 0.0)?;
                tbl.set("burn_duration", 0.0)?;
                tbl.set("flourishing", false)?;
                tbl.set("wind_dir", vec3_to_table(lua, [1.0, 0.0, 0.0])?)?;
                tbl.set("wind_strength", 0.0)?;
                tbl.set("wind_radius", 0.0)?;
                tbl.set("dip_absorbable", false)?;
                tbl.set("wind_carrier", false)?;
                tbl.set("can_dip", false)?;
                tbl.set("consumed", false)?;
            }
            Ok(tbl)
        })?,
    )?;

    elem_api.set(
        "resolve",
        lua.create_function(|_, (target_s, applied_s): (String, String)| -> LuaResult<String> {
            let t = ElementType::parse(&target_s).unwrap_or(ElementType::Default);
            let a = ElementType::parse(&applied_s).unwrap_or(ElementType::Default);
            Ok(resolve_reaction(t, a).as_str().to_string())
        })?,
    )?;

    elem_api.set(
        "brush_state",
        lua.create_function(|lua, entity_opt: Option<u64>| -> LuaResult<Value> {
            let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() else {
                return Ok(Value::Nil);
            };
            let br = b.borrow();
            let eid = entity_opt.map(EntityId).unwrap_or(br.current_owner);
            let Some(brush) = br.element_brushes.get(&eid) else {
                return Ok(Value::Nil);
            };
            let tbl = lua.create_table()?;
            tbl.set("element", brush.dipped_element.as_str())?;
            tbl.set("element_zh", brush.dipped_element.label_zh())?;
            tbl.set("charge", brush.charge)?;
            tbl.set("max_charge", brush.max_charge)?;
            tbl.set("cast_cost", brush.cast_cost)?;
            tbl.set("can_cast", brush.can_cast())?;
            tbl.set("dip_range", brush.dip_range)?;
            tbl.set("cooldown", brush.cooldown_remaining_sec)?;
            tbl.set("total_dips", brush.total_dips)?;
            tbl.set("total_casts", brush.total_casts)?;
            let rgb = brush.dipped_element.color_rgb();
            let c = lua.create_table()?;
            c.set(1, rgb[0])?;
            c.set(2, rgb[1])?;
            c.set(3, rgb[2])?;
            tbl.set("color", c)?;
            Ok(Value::Table(tbl))
        })?,
    )?;

    elem_api.set(
        "recent_reactions",
        lua.create_function(|lua, limit_opt: Option<usize>| -> LuaResult<Table> {
            let out = lua.create_table()?;
            let limit = limit_opt.unwrap_or(10).min(64);
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let br = b.borrow();
                for (i, rec) in br.recent_element_reactions.iter().take(limit).enumerate() {
                    let row = lua.create_table()?;
                    row.set("seq", rec.seq)?;
                    row.set("time", rec.time_sec)?;
                    row.set("target", rec.target_entity.0)?;
                    row.set("target_name", rec.target_name.as_str())?;
                    row.set("target_element", rec.target_element.as_str())?;
                    row.set("target_element_zh", rec.target_element.label_zh())?;
                    row.set("applied_element", rec.applied_element.as_str())?;
                    row.set("applied_element_zh", rec.applied_element.label_zh())?;
                    row.set("reaction", rec.reaction.as_str())?;
                    row.set("reaction_zh", rec.reaction.label_zh())?;
                    row.set("pos", vec3_to_table(lua, rec.world_pos)?)?;
                    row.set("solidified", rec.target_solidified)?;
                    row.set("detail", rec.detail.as_str())?;
                    out.set(i + 1, row)?;
                }
            }
            Ok(out)
        })?,
    )?;

    elem_api.set(
        "find_nearest",
        lua.create_function(
            |lua, (pos_v, radius, exclude_opt): (Value, f32, Option<u64>)| -> LuaResult<Value> {
                let Some(origin) = parse_vec3_value(pos_v) else {
                    return Ok(Value::Nil);
                };
                let o = Vec3::from_array(origin);
                let exclude = exclude_opt.map(EntityId);
                let mut best: Option<(EntityId, f32, ElementType)> = None;
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let br = b.borrow();
                    for (&id, el) in &br.elementals {
                        if Some(id) == exclude || el.consumed || el.primary == ElementType::Default {
                            continue;
                        }
                        if !br.active.get(&id).copied().unwrap_or(true) {
                            continue;
                        }
                        let dip_el = el.element_for_dip(None);
                        if dip_el == ElementType::Default || !el.can_dip_element(dip_el) {
                            continue;
                        }
                        let Some(&epos) = br.positions.get(&id) else {
                            continue;
                        };
                        let d = Vec3::from_array(epos).distance(o);
                        if d <= radius && best.map(|b| d < b.1).unwrap_or(true) {
                            best = Some((id, d, dip_el));
                        }
                    }
                }
                if let Some((id, dist, elem)) = best {
                    let tbl = lua.create_table()?;
                    tbl.set("entity", id.0)?;
                    tbl.set("distance", dist)?;
                    tbl.set("element", elem.as_str())?;
                    tbl.set("element_zh", elem.label_zh())?;
                    Ok(Value::Table(tbl))
                } else {
                    Ok(Value::Nil)
                }
            },
        )?,
    )?;

    elem_api.set(
        "set_primary",
        lua.create_function(
            |lua, (entity_id, elem_s, reset_defaults): (u64, String, Option<bool>)| -> LuaResult<()> {
                if let Some(elem) = ElementType::parse(&elem_s) {
                    if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                        b.borrow_mut().commands.push(ScriptCommand::ElementAction(
                            ScriptElementAction::SetPrimary {
                                entity: EntityId(entity_id),
                                element: elem,
                                reset_defaults: reset_defaults.unwrap_or(false),
                            },
                        ));
                    }
                }
                Ok(())
            },
        )?,
    )?;

    elem_api.set(
        "set_secondary",
        lua.create_function(
            |lua, (entity_id, elem_opt, duration_opt): (u64, Option<String>, Option<f32>)| -> LuaResult<()> {
                let element = elem_opt.and_then(|s| ElementType::parse(&s));
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::ElementAction(
                        ScriptElementAction::SetSecondary {
                            entity: EntityId(entity_id),
                            element,
                            duration_sec: duration_opt,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    elem_api.set(
        "set_traits",
        lua.create_function(|lua, (entity_id, opts): (u64, Table)| -> LuaResult<()> {
            let weight = opts.get::<String>("weight").ok().and_then(|s| {
                match s.trim().to_ascii_lowercase().as_str() {
                    "light" | "轻质" => Some(WeightClass::Light),
                    "heavy" | "重质" => Some(WeightClass::Heavy),
                    _ => None,
                }
            });
            let solidified = opts.get::<bool>("solidified").ok();
            let combustible = opts.get::<bool>("combustible").ok();
            let conductive = opts.get::<bool>("conductive").ok();
            let wind_dir = opts
                .get::<Value>("wind_dir")
                .ok()
                .and_then(parse_vec3_value);
            let wind_strength = opts.get::<f32>("wind_strength").ok();
            let wind_radius = opts.get::<f32>("wind_radius").ok();
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::ElementAction(
                    ScriptElementAction::SetTraits {
                        entity: EntityId(entity_id),
                        weight,
                        solidified,
                        combustible,
                        conductive,
                        wind_dir,
                        wind_strength,
                        wind_radius,
                    },
                ));
            }
            Ok(())
        })?,
    )?;

    elem_api.set(
        "apply",
        lua.create_function(
            |lua, (target_id, applied_s, opts): (u64, String, Option<Table>)| -> LuaResult<()> {
                let Some(applied) = ElementType::parse(&applied_s) else {
                    return Ok(());
                };
                let hit_pos = opts
                    .as_ref()
                    .and_then(|t| t.get::<Value>("pos").ok())
                    .and_then(parse_vec3_value);
                let source = opts
                    .as_ref()
                    .and_then(|t| t.get::<u64>("source").ok())
                    .map(EntityId);
                let wind_dir = opts
                    .as_ref()
                    .and_then(|t| t.get::<Value>("wind_dir").ok())
                    .and_then(parse_vec3_value);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::ElementAction(
                        ScriptElementAction::Apply {
                            target: EntityId(target_id),
                            applied,
                            hit_pos,
                            source,
                            wind_dir,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    elem_api.set(
        "dip_entity",
        lua.create_function(
            |lua, (caster_id, target_id, hit_pos_v): (u64, u64, Option<Value>)| -> LuaResult<()> {
                let hit_pos = hit_pos_v.and_then(parse_vec3_value);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::ElementAction(
                        ScriptElementAction::DipEntity {
                            caster: EntityId(caster_id),
                            target: EntityId(target_id),
                            hit_pos,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    elem_api.set(
        "dip_ray",
        lua.create_function(
            |lua, (caster_id, origin_v, dir_v, max_range): (u64, Value, Value, Option<f32>)| -> LuaResult<()> {
                let (Some(origin), Some(dir)) = (parse_vec3_value(origin_v), parse_vec3_value(dir_v)) else {
                    return Ok(());
                };
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::ElementAction(
                        ScriptElementAction::DipRay {
                            caster: EntityId(caster_id),
                            origin,
                            dir,
                            max_range,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    elem_api.set(
        "cast",
        lua.create_function(
            |lua, (caster_id, origin_v, dir_v): (u64, Value, Value)| -> LuaResult<()> {
                let (Some(origin), Some(dir)) = (parse_vec3_value(origin_v), parse_vec3_value(dir_v)) else {
                    return Ok(());
                };
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::ElementAction(
                        ScriptElementAction::Cast {
                            caster: EntityId(caster_id),
                            origin,
                            dir,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    elem_api.set(
        "clear_brush",
        lua.create_function(|lua, caster_opt: Option<u64>| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                let caster = caster_opt.map(EntityId).unwrap_or(br.current_owner);
                br.commands.push(ScriptCommand::ElementAction(
                    ScriptElementAction::ClearBrush { caster },
                ));
            }
            Ok(())
        })?,
    )?;

    elem_api.set(
        "spray",
        lua.create_function(
            |lua, (elem_s, origin_v, dir_v, count_opt, speed_opt): (String, Value, Value, Option<u8>, Option<f32>)| -> LuaResult<()> {
                let Some(element) = ElementType::parse(&elem_s) else {
                    return Ok(());
                };
                let (Some(origin), Some(dir)) = (parse_vec3_value(origin_v), parse_vec3_value(dir_v)) else {
                    return Ok(());
                };
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    let mut br = b.borrow_mut();
                    let caster = Some(br.current_owner);
                    br.commands.push(ScriptCommand::ElementAction(
                        ScriptElementAction::Spray {
                            element,
                            origin,
                            dir,
                            count: count_opt.unwrap_or(5).clamp(1, 12),
                            speed: speed_opt.unwrap_or(15.0).clamp(2.0, 50.0),
                            caster,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    ctx.set("element", elem_api)?;
    Ok(())
}

fn attach_vfx_and_contact_sdk(lua: &Lua, ctx: &Table) -> LuaResult<()> {
    use crate::commands::ScriptVfxAction;

    let vfx_api = lua.create_table()?;
    vfx_api.set(
        "spawn",
        lua.create_function(
            |lua, (recipe, pos_v, opts): (String, Value, Option<Table>)| -> LuaResult<()> {
                let Some(pos) = parse_vec3_value(pos_v) else {
                    return Ok(());
                };
                let normal = opts
                    .as_ref()
                    .and_then(|t| t.get::<Value>("normal").ok())
                    .and_then(parse_vec3_value)
                    .unwrap_or([0.0, 1.0, 0.0]);
                let scale = opts
                    .as_ref()
                    .and_then(|t| t.get::<f32>("scale").ok())
                    .unwrap_or(1.0);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::VfxAction(
                        ScriptVfxAction::Spawn {
                            recipe,
                            pos,
                            normal,
                            scale,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    vfx_api.set(
        "stop",
        lua.create_function(|lua, handle: u64| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::VfxAction(ScriptVfxAction::Stop { handle }));
            }
            Ok(())
        })?,
    )?;

    vfx_api.set(
        "set_ribbon_emitting",
        lua.create_function(|lua, (eid, emitting): (u64, bool)| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::VfxAction(
                    ScriptVfxAction::SetRibbonEmitting {
                        entity: EntityId(eid),
                        emitting,
                    },
                ));
            }
            Ok(())
        })?,
    )?;
    ctx.set("vfx", vfx_api)?;

    let contact_api = lua.create_table()?;
    contact_api.set(
        "emit",
        lua.create_function(|lua, opts: Table| -> LuaResult<()> {
            let pos = opts
                .get::<Value>("pos")
                .ok()
                .and_then(parse_vec3_value)
                .unwrap_or([0.0; 3]);
            let normal = opts
                .get::<Value>("normal")
                .ok()
                .and_then(parse_vec3_value)
                .unwrap_or([0.0, 1.0, 0.0]);
            let surface_a = opts.get::<String>("surface_a").unwrap_or_default();
            let surface_b = opts.get::<String>("surface_b").unwrap_or_default();
            let kind = opts
                .get::<String>("kind")
                .ok()
                .and_then(|s| engine_vfx::ContactKind::parse(&s))
                .unwrap_or(engine_vfx::ContactKind::Impact);
            let impulse = opts.get::<f32>("impulse").unwrap_or(5.0);
            let explicit_entity_a = opts.get::<u64>("entity_a").ok();
            let entity_b = opts.get::<u64>("entity_b").ok();
            let player_index = opts.get::<u8>("player_index").ok();
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                let entity_a = explicit_entity_a.or(Some(br.current_owner.0));
                br.commands.push(ScriptCommand::VfxAction(
                    ScriptVfxAction::EmitContact(engine_vfx::ContactEvent {
                        pos,
                        normal,
                        surface_a,
                        surface_b,
                        kind,
                        impulse,
                        entity_a,
                        entity_b,
                        player_index,
                    }),
                ));
            }
            Ok(())
        })?,
    )?;
    ctx.set("contact", contact_api)?;
    Ok(())
}

fn parse_vec3_value(v: Value) -> Option<[f32; 3]> {
    let Value::Table(t) = v else {
        return None;
    };
    let x = t.get::<f32>("x").or_else(|_| t.get::<f32>(1)).ok()?;
    let y = t.get::<f32>("y").or_else(|_| t.get::<f32>(2)).ok()?;
    let z = t.get::<f32>("z").or_else(|_| t.get::<f32>(3)).ok()?;
    if x.is_finite() && y.is_finite() && z.is_finite() {
        Some([x, y, z])
    } else {
        None
    }
}

fn parse_vec4_value(v: Value) -> Option<[f32; 4]> {
    let Value::Table(t) = v else {
        return None;
    };
    let x = t.get::<f32>("x").or_else(|_| t.get::<f32>(1)).ok()?;
    let y = t.get::<f32>("y").or_else(|_| t.get::<f32>(2)).ok()?;
    let z = t.get::<f32>("z").or_else(|_| t.get::<f32>(3)).ok()?;
    let w = t.get::<f32>("w").or_else(|_| t.get::<f32>(4)).ok()?;
    if x.is_finite() && y.is_finite() && z.is_finite() && w.is_finite() {
        Some([x, y, z, w])
    } else {
        None
    }
}

fn lua_value_to_json(v: &Value) -> serde_json::Value {
    match v {
        Value::Nil => serde_json::Value::Null,
        Value::Boolean(b) => serde_json::Value::Bool(*b),
        Value::Integer(i) => serde_json::json!(*i),
        Value::Number(n) => serde_json::json!(*n),
        Value::String(s) => s
            .to_str()
            .map(|st| serde_json::Value::String(st.to_string()))
            .unwrap_or(serde_json::Value::Null),
        Value::Table(t) => {
            let seq_len = t.raw_len();
            if seq_len > 0 {
                let mut arr = Vec::with_capacity(seq_len);
                for i in 1..=seq_len {
                    if let Ok(item) = t.raw_get::<Value>(i) {
                        arr.push(lua_value_to_json(&item));
                    }
                }
                return serde_json::Value::Array(arr);
            }
            let mut map = serde_json::Map::new();
            for pair in t.clone().pairs::<Value, Value>().flatten() {
                if let Value::String(k) = pair.0 {
                    if let Ok(ks) = k.to_str() {
                        map.insert(ks.to_string(), lua_value_to_json(&pair.1));
                    }
                }
            }
            serde_json::Value::Object(map)
        }
        _ => serde_json::Value::Null,
    }
}

fn attach_spline_and_curve_sdk(lua: &Lua, ctx: &Table) -> LuaResult<()> {
    let spline_api = lua.create_table()?;

    spline_api.set(
        "length",
        lua.create_function(|lua, eid: u64| -> LuaResult<f32> {
            let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() else {
                return Ok(0.0);
            };
            let br = b.borrow();
            let Some((mat, sp)) = br.splines.get(&EntityId(eid)) else {
                return Ok(0.0);
            };
            let lut = sp.lut_readonly();
            let s = mat.x_axis.truncate().length()
                .max(mat.y_axis.truncate().length())
                .max(mat.z_axis.truncate().length())
                .max(1e-4);
            Ok(lut.total_length * s)
        })?,
    )?;

    spline_api.set(
        "point_count",
        lua.create_function(|lua, eid: u64| -> LuaResult<usize> {
            let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() else {
                return Ok(0);
            };
            Ok(b.borrow()
                .splines
                .get(&EntityId(eid))
                .map(|(_, sp)| sp.spline.points.len())
                .unwrap_or(0))
        })?,
    )?;

    spline_api.set(
        "sample",
        lua.create_function(
            |lua, (eid, t, normalized): (u64, f32, Option<bool>)| -> LuaResult<Value> {
                let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() else {
                    return Ok(Value::Nil);
                };
                let br = b.borrow();
                let Some((mat, sp)) = br.splines.get(&EntityId(eid)) else {
                    return Ok(Value::Nil);
                };
                let lut = sp.lut_readonly();
                let local_sp = if normalized.unwrap_or(false) {
                    lut.sample_normalized(t)
                } else {
                    lut.sample_by_distance(t)
                };
                let ws = local_sp.transform_world(*mat);
                let out = lua.create_table()?;
                out.set("pos", vec3_to_table(lua, ws.pos)?)?;
                out.set("tangent", vec3_to_table(lua, ws.tangent)?)?;
                out.set("normal", vec3_to_table(lua, ws.normal)?)?;
                out.set("binormal", vec3_to_table(lua, ws.binormal)?)?;
                out.set("rot_deg", vec3_to_table(lua, ws.euler_deg())?)?;
                out.set("distance", ws.distance)?;
                out.set("t", ws.t)?;
                out.set("radius", ws.radius)?;
                out.set("width", ws.width)?;
                out.set("bank_deg", ws.bank_deg)?;
                Ok(Value::Table(out))
            },
        )?,
    )?;

    spline_api.set(
        "closest_point",
        lua.create_function(|lua, (eid, pos_v): (u64, Value)| -> LuaResult<Value> {
            let Some(pos) = parse_vec3_value(pos_v) else {
                return Ok(Value::Nil);
            };
            let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() else {
                return Ok(Value::Nil);
            };
            let br = b.borrow();
            let Some((mat, sp)) = br.splines.get(&EntityId(eid)) else {
                return Ok(Value::Nil);
            };
            let local_q = mat.inverse().transform_point3(glam::Vec3::from(pos));
            let lut = sp.lut_readonly();
            let cp = lut.closest_point(local_q);
            let ws = cp.sample.transform_world(*mat);
            let out = lua.create_table()?;
            out.set("pos", vec3_to_table(lua, ws.pos)?)?;
            out.set("distance", ws.distance)?;
            out.set("t", ws.t)?;
            out.set(
                "dist_sq",
                (glam::Vec3::from(pos) - ws.pos_vec()).length_squared(),
            )?;
            out.set("tangent", vec3_to_table(lua, ws.tangent)?)?;
            Ok(Value::Table(out))
        })?,
    )?;

    spline_api.set(
        "set_point",
        lua.create_function(
            |lua, (eid, idx_1based, pos_v, radius, width): (u64, usize, Value, Option<f32>, Option<f32>)| -> LuaResult<()> {
                let Some(pos) = parse_vec3_value(pos_v) else {
                    return Ok(());
                };
                if idx_1based == 0 {
                    return Ok(());
                }
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::SplineSetPoint {
                        entity: EntityId(eid),
                        index: idx_1based - 1,
                        pos,
                        radius,
                        width,
                    });
                }
                Ok(())
            },
        )?,
    )?;

    spline_api.set(
        "add_point",
        lua.create_function(
            |lua, (eid, pos_v, radius, width): (u64, Value, Option<f32>, Option<f32>)| -> LuaResult<()> {
                let Some(pos) = parse_vec3_value(pos_v) else {
                    return Ok(());
                };
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::SplineAddPoint {
                        entity: EntityId(eid),
                        pos,
                        radius: radius.unwrap_or(0.25),
                        width: width.unwrap_or(1.5),
                    });
                }
                Ok(())
            },
        )?,
    )?;

    spline_api.set(
        "set_follower",
        lua.create_function(
            |lua, (eid, opts): (u64, Table)| -> LuaResult<()> {
                let speed = opts.get::<Option<f32>>("speed").ok().flatten();
                let distance = opts.get::<Option<f32>>("distance").ok().flatten();
                let enabled = opts.get::<Option<bool>>("enabled").ok().flatten();
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::SplineSetFollower {
                        entity: EntityId(eid),
                        speed,
                        distance,
                        enabled,
                    });
                }
                Ok(())
            },
        )?,
    )?;

    ctx.set("spline", spline_api)?;

    // Stateless `ctx.curve.eval(easing_name_or_bezier_table, t)`
    let curve_api = lua.create_table()?;
    curve_api.set(
        "eval",
        lua.create_function(|_, (spec, t): (Value, f32)| -> LuaResult<f32> {
            match spec {
                Value::String(s) => {
                    let ease = s
                        .to_str()
                        .ok()
                        .and_then(|txt| engine_curve::Easing::parse(&txt))
                        .unwrap_or(engine_curve::Easing::Linear);
                    Ok(ease.eval(t))
                }
                Value::Table(tbl) => {
                    if let (Ok(x1), Ok(y1), Ok(x2), Ok(y2)) = (
                        tbl.get::<f32>("x1"),
                        tbl.get::<f32>("y1"),
                        tbl.get::<f32>("x2"),
                        tbl.get::<f32>("y2"),
                    ) {
                        return Ok(engine_curve::eval_cubic_bezier(t, x1, y1, x2, y2));
                    }
                    // Array of `{time, value}` keys
                    let mut keys = Vec::new();
                    for pair in tbl.sequence_values::<Table>().flatten() {
                        if let (Ok(kt), Ok(kv)) = (pair.get::<f32>("time"), pair.get::<f32>("value")) {
                            keys.push(engine_curve::CurveKey::linear(kt, kv));
                        }
                    }
                    if !keys.is_empty() {
                        let c = engine_curve::Curve1D::from_keys(keys);
                        return Ok(c.eval(t));
                    }
                    Ok(t.clamp(0.0, 1.0))
                }
                _ => Ok(t.clamp(0.0, 1.0)),
            }
        })?,
    )?;
    ctx.set("curve", curve_api)?;
    Ok(())
}

fn parse_debug_rgba(val: Option<Value>, fallback: [u8; 4]) -> [u8; 4] {
    let Some(Value::Table(t)) = val else {
        return fallback;
    };
    let r = t.get::<u8>(1).unwrap_or(fallback[0]);
    let g = t.get::<u8>(2).unwrap_or(fallback[1]);
    let b = t.get::<u8>(3).unwrap_or(fallback[2]);
    let a = t.get::<u8>(4).unwrap_or(255);
    [r, g, b, a]
}

fn attach_debug_sdk(lua: &Lua, ctx: &Table, source: &str) -> LuaResult<()> {
    use crate::commands::ScriptDebugAction;
    use engine_debug::{DebugDrawCategory, DebugPrimitive, LogCategory, LogLevel};

    let src_dbg = source.to_string();
    ctx.set(
        "log_debug",
        lua.create_function(move |lua, msg: String| -> LuaResult<()> {
            let owner_id = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| b.borrow().current_owner.0)
                .unwrap_or(0);
            engine_debug::global_log_hub().push_structured(
                LogLevel::Debug,
                LogCategory::Script,
                None,
                src_dbg.clone(),
                msg,
                None,
                Some(owner_id),
                None,
            );
            Ok(())
        })?,
    )?;

    let src_trc = source.to_string();
    ctx.set(
        "log_trace",
        lua.create_function(move |lua, msg: String| -> LuaResult<()> {
            let owner_id = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| b.borrow().current_owner.0)
                .unwrap_or(0);
            engine_debug::global_log_hub().push_structured(
                LogLevel::Trace,
                LogCategory::Script,
                None,
                src_trc.clone(),
                msg,
                None,
                Some(owner_id),
                None,
            );
            Ok(())
        })?,
    )?;

    let debug_api = lua.create_table()?;

    debug_api.set(
        "draw_line",
        lua.create_function(
            |lua, (a_v, b_v, col_v, dur): (Value, Value, Option<Value>, Option<f32>)| -> LuaResult<()> {
                let start = parse_vec3(&a_v)?;
                let end = parse_vec3(&b_v)?;
                let color = parse_debug_rgba(col_v, [80, 235, 140, 255]);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::DebugAction(
                        ScriptDebugAction::Draw {
                            primitive: DebugPrimitive::Line { start, end },
                            color,
                            category: DebugDrawCategory::User,
                            duration_sec: dur.unwrap_or(0.0),
                            thickness: 1.5,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    debug_api.set(
        "draw_ray",
        lua.create_function(
            |lua, (o_v, d_v, len, col_v, dur): (Value, Value, f32, Option<Value>, Option<f32>)| -> LuaResult<()> {
                let origin = parse_vec3(&o_v)?;
                let dir = parse_vec3(&d_v)?;
                let color = parse_debug_rgba(col_v, [255, 220, 75, 255]);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::DebugAction(
                        ScriptDebugAction::Draw {
                            primitive: DebugPrimitive::Ray {
                                origin,
                                dir,
                                length: len,
                            },
                            color,
                            category: DebugDrawCategory::User,
                            duration_sec: dur.unwrap_or(0.0),
                            thickness: 1.5,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    debug_api.set(
        "draw_arrow",
        lua.create_function(
            |lua, (a_v, b_v, col_v, dur): (Value, Value, Option<Value>, Option<f32>)| -> LuaResult<()> {
                let start = parse_vec3(&a_v)?;
                let end = parse_vec3(&b_v)?;
                let color = parse_debug_rgba(col_v, [110, 210, 255, 255]);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::DebugAction(
                        ScriptDebugAction::Draw {
                            primitive: DebugPrimitive::Arrow {
                                start,
                                end,
                                head_size: 0.18,
                            },
                            color,
                            category: DebugDrawCategory::User,
                            duration_sec: dur.unwrap_or(0.0),
                            thickness: 1.8,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    debug_api.set(
        "draw_box",
        lua.create_function(
            |lua, (c_v, h_v, col_v, dur): (Value, Value, Option<Value>, Option<f32>)| -> LuaResult<()> {
                let center = parse_vec3(&c_v)?;
                let half_extents = parse_vec3(&h_v)?;
                let color = parse_debug_rgba(col_v, [255, 165, 65, 255]);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::DebugAction(
                        ScriptDebugAction::Draw {
                            primitive: DebugPrimitive::Box {
                                center,
                                half_extents,
                            },
                            color,
                            category: DebugDrawCategory::User,
                            duration_sec: dur.unwrap_or(0.0),
                            thickness: 1.5,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    debug_api.set(
        "draw_sphere",
        lua.create_function(
            |lua, (c_v, radius, col_v, dur): (Value, f32, Option<Value>, Option<f32>)| -> LuaResult<()> {
                let center = parse_vec3(&c_v)?;
                let color = parse_debug_rgba(col_v, [95, 225, 255, 255]);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::DebugAction(
                        ScriptDebugAction::Draw {
                            primitive: DebugPrimitive::Sphere {
                                center,
                                radius,
                                segments: 20,
                            },
                            color,
                            category: DebugDrawCategory::User,
                            duration_sec: dur.unwrap_or(0.0),
                            thickness: 1.5,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    debug_api.set(
        "draw_capsule",
        lua.create_function(
            |lua, (c_v, radius, half_h, col_v, dur): (Value, f32, f32, Option<Value>, Option<f32>)| -> LuaResult<()> {
                let center = parse_vec3(&c_v)?;
                let color = parse_debug_rgba(col_v, [160, 255, 110, 255]);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::DebugAction(
                        ScriptDebugAction::Draw {
                            primitive: DebugPrimitive::Capsule {
                                center,
                                radius,
                                half_height: half_h,
                            },
                            color,
                            category: DebugDrawCategory::User,
                            duration_sec: dur.unwrap_or(0.0),
                            thickness: 1.5,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    debug_api.set(
        "draw_axes",
        lua.create_function(
            |lua, (o_v, size, dur): (Value, Option<f32>, Option<f32>)| -> LuaResult<()> {
                let origin = parse_vec3(&o_v)?;
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::DebugAction(
                        ScriptDebugAction::Draw {
                            primitive: DebugPrimitive::Axes {
                                origin,
                                size: size.unwrap_or(0.5),
                            },
                            color: [255, 255, 255, 255],
                            category: DebugDrawCategory::User,
                            duration_sec: dur.unwrap_or(0.0),
                            thickness: 1.8,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    debug_api.set(
        "draw_text_3d",
        lua.create_function(
            |lua, (p_v, text, col_v, dur): (Value, String, Option<Value>, Option<f32>)| -> LuaResult<()> {
                let pos = parse_vec3(&p_v)?;
                let color = parse_debug_rgba(col_v, [255, 240, 140, 255]);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::DebugAction(
                        ScriptDebugAction::Draw {
                            primitive: DebugPrimitive::WorldText { pos, text },
                            color,
                            category: DebugDrawCategory::User,
                            duration_sec: dur.unwrap_or(0.0),
                            thickness: 1.0,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    debug_api.set(
        "clear_draw",
        lua.create_function(|lua, ()| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::DebugAction(ScriptDebugAction::ClearDraw));
            }
            Ok(())
        })?,
    )?;

    debug_api.set(
        "cvar_get",
        lua.create_function(|lua, name: String| -> LuaResult<Option<String>> {
            let key = name.trim().to_ascii_lowercase();
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| b.borrow().cvar_snapshot.get(&key).cloned()))
        })?,
    )?;

    debug_api.set(
        "cvar_set",
        lua.create_function(|lua, (name, val): (String, Value)| -> LuaResult<()> {
            let val_str = match val {
                Value::Boolean(b) => b.to_string(),
                Value::Integer(i) => i.to_string(),
                Value::Number(f) => f.to_string(),
                Value::String(s) => s.to_str().map(|x| x.to_string()).unwrap_or_default(),
                _ => String::new(),
            };
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::DebugAction(
                    ScriptDebugAction::CVarSet {
                        name,
                        value: val_str,
                    },
                ));
            }
            Ok(())
        })?,
    )?;

    debug_api.set(
        "exec",
        lua.create_function(|lua, line: String| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::DebugAction(
                    ScriptDebugAction::ConsoleExec { line },
                ));
            }
            Ok(())
        })?,
    )?;

    debug_api.set(
        "profile_begin",
        lua.create_function(|lua, name: String| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .active_profile_scopes
                    .push((name, engine_core::time::Instant::now()));
            }
            Ok(())
        })?,
    )?;

    debug_api.set(
        "profile_end",
        lua.create_function(|lua, _name: Option<String>| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                if let Some((scope_name, start)) = br.active_profile_scopes.pop() {
                    let dur_us = start.elapsed().as_micros() as u64;
                    br.commands.push(ScriptCommand::DebugAction(
                        ScriptDebugAction::ProfileScope {
                            name: format!("Luau::{scope_name}"),
                            duration_us: dur_us,
                        },
                    ));
                }
            }
            Ok(())
        })?,
    )?;

    debug_api.set(
        "stats",
        lua.create_function(|lua, ()| -> LuaResult<Table> {
            let st = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| b.borrow().profiler_stats.clone())
                .unwrap_or_default();
            let t = lua.create_table()?;
            t.set("fps_avg", st.fps_avg)?;
            t.set("frame_ms_avg", st.frame_ms_avg)?;
            t.set("frame_ms_p50", st.frame_ms_p50)?;
            t.set("frame_ms_p95", st.frame_ms_p95)?;
            t.set("frame_ms_p99", st.frame_ms_p99)?;
            t.set("frame_ms_max", st.frame_ms_max)?;
            t.set("sample_count", st.sample_count)?;
            Ok(t)
        })?,
    )?;

    let src_log = source.to_string();
    debug_api.set(
        "log",
        lua.create_function(
            move |lua, (level_s, msg, fields_v, code_opt): (String, String, Option<Value>, Option<String>)| -> LuaResult<()> {
                let level = LogLevel::parse(&level_s).unwrap_or(LogLevel::Info);
                let fields = fields_v
                    .and_then(|v| lua.from_value::<serde_json::Value>(v).ok())
                    .filter(|v| !v.is_null());
                let owner_id = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| b.borrow().current_owner.0)
                    .unwrap_or(0);
                engine_debug::global_log_hub().push_structured(
                    level,
                    LogCategory::Game,
                    code_opt,
                    src_log.clone(),
                    msg,
                    None,
                    Some(owner_id),
                    fields,
                );
                Ok(())
            },
        )?,
    )?;

    let src_assert = source.to_string();
    debug_api.set(
        "assert",
        lua.create_function(move |lua, (cond, msg): (bool, Option<String>)| -> LuaResult<bool> {
            if !cond {
                let owner_id = lua
                    .app_data_ref::<RefCell<FrameBridge>>()
                    .map(|b| b.borrow().current_owner.0)
                    .unwrap_or(0);
                engine_debug::global_log_hub().push_structured(
                    LogLevel::Error,
                    LogCategory::Script,
                    Some("LUAU_ASSERT_FAILED".into()),
                    src_assert.clone(),
                    msg.unwrap_or_else(|| "Luau ctx.debug.assert failed".into()),
                    None,
                    Some(owner_id),
                    None,
                );
            }
            Ok(cond)
        })?,
    )?;

    ctx.set("debug", debug_api)?;
    Ok(())
}

fn attach_enhanced_input_player_methods(
    lua: &Lua,
    tbl: &Table,
    player_index: u8,
) -> LuaResult<()> {
    use crate::commands::ScriptInputAction;

    tbl.set(
        "action",
        lua.create_function(move |lua, name: String| -> LuaResult<Table> {
            let st = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .and_then(|p| p.actions.get(&name).cloned())
                })
                .unwrap_or_default();
            let out = lua.create_table()?;
            out.set("event", st.event.as_str())?;
            out.set("triggered", st.triggered)?;
            out.set("started", st.started)?;
            out.set("ongoing", st.ongoing)?;
            out.set("completed", st.completed)?;
            out.set("canceled", st.canceled)?;
            out.set("value", st.value.as_axis1d())?;
            out.set("vec2", vec2_to_table(lua, st.value.as_axis2d())?)?;
            out.set("vec3", vec3_to_table(lua, st.value.as_axis3d())?)?;
            out.set("elapsed_ongoing", st.elapsed_ongoing_sec)?;
            out.set("elapsed_triggered", st.elapsed_triggered_sec)?;
            out.set("buffered", st.buffer_remaining_sec > 0.0)?;
            out.set("buffer_remaining", st.buffer_remaining_sec)?;
            Ok(out)
        })?,
    )?;

    tbl.set(
        "action_vec2",
        lua.create_function(move |lua, name: String| -> LuaResult<Table> {
            let v = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .and_then(|p| p.actions.get(&name).map(|s| s.value.as_axis2d()))
                })
                .unwrap_or([0.0, 0.0]);
            vec2_to_table(lua, v)
        })?,
    )?;

    tbl.set(
        "action_vec3",
        lua.create_function(move |lua, name: String| -> LuaResult<Table> {
            let v = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .and_then(|p| p.actions.get(&name).map(|s| s.value.as_axis3d()))
                })
                .unwrap_or([0.0, 0.0, 0.0]);
            vec3_to_table(lua, v)
        })?,
    )?;

    tbl.set(
        "action_axis1d",
        lua.create_function(move |lua, name: String| -> LuaResult<f32> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .and_then(|p| p.actions.get(&name).map(|s| s.value.as_axis1d()))
                })
                .unwrap_or(0.0))
        })?,
    )?;

    tbl.set(
        "action_triggered",
        lua.create_function(move |lua, name: String| -> LuaResult<bool> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .and_then(|p| p.actions.get(&name).map(|s| s.triggered))
                })
                .unwrap_or(false))
        })?,
    )?;

    tbl.set(
        "action_started",
        lua.create_function(move |lua, name: String| -> LuaResult<bool> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .and_then(|p| p.actions.get(&name).map(|s| s.started))
                })
                .unwrap_or(false))
        })?,
    )?;

    tbl.set(
        "action_ongoing",
        lua.create_function(move |lua, name: String| -> LuaResult<bool> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .and_then(|p| p.actions.get(&name).map(|s| s.ongoing))
                })
                .unwrap_or(false))
        })?,
    )?;

    tbl.set(
        "action_completed",
        lua.create_function(move |lua, name: String| -> LuaResult<bool> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .and_then(|p| p.actions.get(&name).map(|s| s.completed))
                })
                .unwrap_or(false))
        })?,
    )?;

    tbl.set(
        "action_canceled",
        lua.create_function(move |lua, name: String| -> LuaResult<bool> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .and_then(|p| p.actions.get(&name).map(|s| s.canceled))
                })
                .unwrap_or(false))
        })?,
    )?;

    tbl.set(
        "action_elapsed",
        lua.create_function(move |lua, name: String| -> LuaResult<f32> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .and_then(|p| {
                            p.actions.get(&name).map(|s| {
                                s.elapsed_ongoing_sec.max(s.elapsed_triggered_sec)
                            })
                        })
                })
                .unwrap_or(0.0))
        })?,
    )?;

    tbl.set(
        "consume_buffered",
        lua.create_function(move |lua, name: String| -> LuaResult<bool> {
            let mut consumed = false;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                let mut br = b.borrow_mut();
                if let Some(p) = br.enhanced_input.player_mut(player_index) {
                    if let Some(st) = p.actions.get_mut(&name) {
                        if st.buffer_remaining_sec > 0.0 || st.triggered {
                            st.buffer_remaining_sec = 0.0;
                            consumed = true;
                        }
                    }
                }
                if consumed {
                    br.commands
                        .push(ScriptCommand::InputAction(ScriptInputAction::ConsumeBuffered {
                            player_index,
                            action: name,
                        }));
                }
            }
            Ok(consumed)
        })?,
    )?;

    tbl.set(
        "add_context",
        lua.create_function(move |lua, (context, priority): (String, Option<i32>)| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::InputAction(ScriptInputAction::AddContext {
                        player_index,
                        context,
                        priority: priority.unwrap_or(0),
                    }));
            }
            Ok(())
        })?,
    )?;

    tbl.set(
        "remove_context",
        lua.create_function(move |lua, context: String| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::InputAction(ScriptInputAction::RemoveContext {
                        player_index,
                        context,
                    }));
            }
            Ok(())
        })?,
    )?;

    tbl.set(
        "clear_contexts",
        lua.create_function(move |lua, ()| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::InputAction(ScriptInputAction::ClearContexts {
                        player_index,
                    }));
            }
            Ok(())
        })?,
    )?;

    tbl.set(
        "active_contexts",
        lua.create_function(move |lua, ()| -> LuaResult<Table> {
            let out = lua.create_table()?;
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                if let Some(p) = b.borrow().enhanced_input.player(player_index) {
                    for (i, c) in p.active_contexts.iter().enumerate() {
                        let row = lua.create_table()?;
                        row.set("name", c.name.as_str())?;
                        row.set("priority", c.priority)?;
                        out.set(i + 1, row)?;
                    }
                }
            }
            Ok(out)
        })?,
    )?;

    tbl.set(
        "active_scheme",
        lua.create_function(move |lua, ()| -> LuaResult<String> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .map(|p| p.active_scheme.clone())
                })
                .unwrap_or_else(|| "KeyboardMouse".to_string()))
        })?,
    )?;

    tbl.set(
        "binding_display",
        lua.create_function(move |lua, action: String| -> LuaResult<String> {
            Ok(lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .and_then(|b| {
                    b.borrow()
                        .enhanced_input
                        .player(player_index)
                        .and_then(|p| p.prompts.get(&action).cloned())
                })
                .unwrap_or_default())
        })?,
    )?;

    tbl.set(
        "begin_rebind",
        lua.create_function(
            move |lua,
                  (context, action, mapping_index, timeout_sec): (
                String,
                String,
                Option<usize>,
                Option<f32>,
            )|
                  -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::InputAction(
                        ScriptInputAction::BeginRebind {
                            player_index,
                            context,
                            action,
                            mapping_index: mapping_index.unwrap_or(0),
                            timeout_sec: timeout_sec.unwrap_or(10.0),
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    tbl.set(
        "cancel_rebind",
        lua.create_function(move |lua, ()| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::InputAction(ScriptInputAction::CancelRebind));
            }
            Ok(())
        })?,
    )?;

    tbl.set(
        "rebind_status",
        lua.create_function(move |lua, ()| -> LuaResult<Table> {
            let st = lua
                .app_data_ref::<RefCell<FrameBridge>>()
                .map(|b| b.borrow().enhanced_input.rebind_state.clone())
                .unwrap_or_default();
            let out = lua.create_table()?;
            match st {
                engine_input::RebindListenState::Idle => {
                    out.set("state", "idle")?;
                }
                engine_input::RebindListenState::Listening {
                    context,
                    action,
                    mapping_index,
                    timeout_sec,
                    ..
                } => {
                    out.set("state", "listening")?;
                    out.set("context", context)?;
                    out.set("action", action)?;
                    out.set("mapping_index", mapping_index)?;
                    out.set("timeout_sec", timeout_sec)?;
                }
                engine_input::RebindListenState::Completed {
                    context,
                    action,
                    mapping_index,
                    new_key,
                    conflicts,
                } => {
                    out.set("state", "completed")?;
                    out.set("context", context)?;
                    out.set("action", action)?;
                    out.set("mapping_index", mapping_index)?;
                    out.set("key", new_key.to_string())?;
                    out.set("conflict_count", conflicts.len())?;
                }
                engine_input::RebindListenState::Canceled => {
                    out.set("state", "canceled")?;
                }
            }
            Ok(out)
        })?,
    )?;

    tbl.set(
        "save_overrides",
        lua.create_function(move |lua, ()| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::InputAction(ScriptInputAction::SaveOverrides {
                        player_index,
                    }));
            }
            Ok(())
        })?,
    )?;

    tbl.set(
        "reset_overrides",
        lua.create_function(move |lua, ()| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::InputAction(
                    ScriptInputAction::ResetOverrides { player_index },
                ));
            }
            Ok(())
        })?,
    )?;

    tbl.set(
        "rumble",
        lua.create_function(
            move |lua, (low, high, duration_sec): (f32, f32, f32)| -> LuaResult<()> {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::InputAction(
                        ScriptInputAction::PlayRumble {
                            player_index,
                            low_freq: low,
                            high_freq: high,
                            duration_sec,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;

    tbl.set(
        "stop_rumble",
        lua.create_function(move |lua, ()| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::InputAction(ScriptInputAction::StopRumble {
                        player_index,
                    }));
            }
            Ok(())
        })?,
    )?;

    Ok(())
}

fn attach_render_ext_sdk(lua: &Lua, ctx: &Table) -> LuaResult<()> {
    use crate::commands::{
        DynamicSplatPointDto, ScriptRenderExtCmd, ScriptSplatActiveCountCmd, ScriptSplatPatchCmd,
        ScriptTextureCmd,
    };

    // ── ctx.render ────────────────────────────────────────────────────────────
    let render_api = lua.create_table()?;
    render_api.set(
        "load_graph",
        lua.create_function(|lua, uri: String| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::RenderExt(ScriptRenderExtCmd::LoadGraph { uri }));
            }
            Ok(())
        })?,
    )?;
    render_api.set(
        "set_enabled",
        lua.create_function(|lua, (name, enabled): (String, bool)| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::RenderExt(
                    ScriptRenderExtCmd::SetGraphEnabled { name, enabled },
                ));
            }
            Ok(())
        })?,
    )?;
    render_api.set(
        "set_param",
        lua.create_function(|lua, (graph, buffer, vals): (String, String, Table)| -> LuaResult<()> {
            let mut values = Vec::new();
            for pair in vals.sequence_values::<f32>() {
                if let Ok(v) = pair {
                    values.push(v);
                }
            }
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut().commands.push(ScriptCommand::RenderExt(
                    ScriptRenderExtCmd::SetParamFloats {
                        graph,
                        buffer,
                        values,
                    },
                ));
            }
            Ok(())
        })?,
    )?;
    render_api.set(
        "apply_lighting_preset",
        lua.create_function(|lua, arg: Value| -> LuaResult<()> {
            let uri_or_json = match arg {
                Value::String(s) => s.to_str()?.to_string(),
                other => lua_value_to_json(&other).to_string(),
            };
            if !uri_or_json.trim().is_empty() {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::RenderExt(
                        ScriptRenderExtCmd::ApplyLightingPreset { uri_or_json },
                    ));
                }
            }
            Ok(())
        })?,
    )?;
    ctx.set("render", render_api)?;

    // ── ctx.texture ───────────────────────────────────────────────────────────
    let tex_api = lua.create_table()?;
    tex_api.set(
        "create",
        lua.create_function(
            |lua, (name, width, height, format): (String, u32, u32, Option<String>)| -> LuaResult<()> {
                let fmt = format.unwrap_or_else(|| "rgba8_srgb".to_string());
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::Texture(
                        ScriptTextureCmd::Create {
                            name,
                            width,
                            height,
                            format: fmt,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;
    tex_api.set(
        "upload_rgba8",
        lua.create_function(
            |lua, (name, width, height, data, srgb): (String, u32, u32, Value, Option<bool>)| -> LuaResult<()> {
                let mut bytes = Vec::new();
                match data {
                    Value::String(s) => bytes.extend_from_slice(&s.as_bytes()),
                    Value::Table(t) => {
                        for v in t.sequence_values::<u8>().flatten() {
                            bytes.push(v);
                        }
                    }
                    _ => {}
                }
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::Texture(
                        ScriptTextureCmd::UploadRgba8 {
                            name,
                            width,
                            height,
                            srgb: srgb.unwrap_or(true),
                            bytes,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;
    tex_api.set(
        "draw_text_grid",
        lua.create_function(
            |lua, (name, cols, rows, text, fg, bg): (String, u32, u32, String, Option<Value>, Option<Value>)| -> LuaResult<()> {
                let fg_rgba = parse_debug_rgba(fg, [255, 255, 255, 255]);
                let bg_rgba = parse_debug_rgba(bg, [0, 0, 0, 255]);
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::Texture(
                        ScriptTextureCmd::DrawTextGrid {
                            name,
                            cols,
                            rows,
                            text,
                            fg: fg_rgba,
                            bg: bg_rgba,
                        },
                    ));
                }
                Ok(())
            },
        )?,
    )?;
    ctx.set("texture", tex_api)?;

    // ── ctx.splat ─────────────────────────────────────────────────────────────
    let splat_api = lua.create_table()?;
    splat_api.set(
        "update_range",
        lua.create_function(|lua, (entity_id, offset, pts_tbl): (u64, u32, Table)| -> LuaResult<()> {
            let mut splats = Vec::new();
            for item in pts_tbl.sequence_values::<Table>().flatten() {
                let pos = item
                    .get::<Value>("pos")
                    .ok()
                    .and_then(parse_vec3_value)
                    .unwrap_or([0.0, 0.0, 0.0]);
                let scale = item
                    .get::<Value>("scale")
                    .ok()
                    .and_then(parse_vec3_value)
                    .unwrap_or([0.06, 0.06, 0.06]);
                let normal = item
                    .get::<Value>("normal")
                    .ok()
                    .and_then(parse_vec3_value)
                    .unwrap_or([0.0, 1.0, 0.0]);
                let col_rgba = item
                    .get::<Value>("color")
                    .ok()
                    .and_then(|v| parse_rgba(&v))
                    .unwrap_or([255, 255, 255, 255]);
                let opacity = item.get::<f32>("opacity").unwrap_or(1.0);
                let rot = item.get::<Value>("rot").ok().and_then(parse_vec4_value);
                let footprint = item.get::<u32>("footprint").ok();
                let outline_group_id = item.get::<u32>("outline_group_id").ok();
                let ramp_id = item.get::<u32>("ramp_id").ok();
                let mat_slot = item
                    .get::<u32>("mat_slot")
                    .ok()
                    .map(|n| n.min(2047) as u16);
                splats.push(DynamicSplatPointDto {
                    pos,
                    scale,
                    rot,
                    color: [col_rgba[0], col_rgba[1], col_rgba[2]],
                    opacity,
                    normal,
                    footprint,
                    outline_group_id,
                    ramp_id,
                    mat_slot,
                });
                if splats.len() >= 16_384 {
                    break;
                }
            }
            if !splats.is_empty() {
                if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                    b.borrow_mut().commands.push(ScriptCommand::SplatPatch(
                        ScriptSplatPatchCmd {
                            entity: EntityId(entity_id),
                            offset,
                            splats,
                        },
                    ));
                }
            }
            Ok(())
        })?,
    )?;
    splat_api.set(
        "set_active_count",
        lua.create_function(|lua, (entity_id, count): (u64, u32)| -> LuaResult<()> {
            if let Some(b) = lua.app_data_ref::<RefCell<FrameBridge>>() {
                b.borrow_mut()
                    .commands
                    .push(ScriptCommand::SplatSetActiveCount(
                        ScriptSplatActiveCountCmd {
                            entity: EntityId(entity_id),
                            count,
                        },
                    ));
            }
            Ok(())
        })?,
    )?;
    ctx.set("splat", splat_api)?;

    Ok(())
}

#[cfg(test)]
mod mouse_button_tests {
    use super::parse_mouse_button;
    use mlua::{Lua, Value};

    #[test]
    fn mouse_buttons_map_0_left_1_right_2_middle_distinctly() {
        let lua = Lua::new();
        assert_eq!(parse_mouse_button(Value::Integer(0)), Some(0));
        assert_eq!(parse_mouse_button(Value::Integer(1)), Some(1));
        assert_eq!(parse_mouse_button(Value::Integer(2)), Some(2));
        assert_eq!(parse_mouse_button(Value::Number(0.0)), Some(0));
        assert_eq!(parse_mouse_button(Value::Number(1.0)), Some(1));
        assert_eq!(parse_mouse_button(Value::Number(2.0)), Some(2));
        assert_eq!(
            parse_mouse_button(Value::String(lua.create_string("left").unwrap())),
            Some(0)
        );
        assert_eq!(
            parse_mouse_button(Value::String(lua.create_string("right").unwrap())),
            Some(1)
        );
        assert_eq!(
            parse_mouse_button(Value::String(lua.create_string("middle").unwrap())),
            Some(2)
        );
    }
}
