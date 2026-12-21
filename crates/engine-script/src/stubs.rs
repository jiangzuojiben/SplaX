//! Auto-generated Luau LSP type stubs (`splax.d.luau`) and `.luaurc` configuration
//! for closed-source SplaX game projects (`splax script types` / `splax sdk dump-stubs`).

use std::collections::{BTreeMap, BTreeSet};

/// Diagnostic emitted by `validate_script_sdk_symbols` when a Luau script calls a nonexistent `ctx.*` API.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ScriptSymbolDiagnostic {
    pub line: usize,
    pub symbol: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub did_you_mean: Vec<String>,
}

/// Parse `generate_luau_type_stubs()` into:
/// - `ctx_fields`: top-level `ScriptContext` field -> type expression
/// - `api_members`: exported `*Api` type name -> set of valid member names
pub fn parse_sdk_symbol_table() -> (BTreeMap<String, String>, BTreeMap<String, BTreeSet<String>>) {
    let stubs = generate_luau_type_stubs();
    let mut ctx_fields: BTreeMap<String, String> = BTreeMap::new();
    let mut api_members: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut api_inherits: Vec<(String, String)> = Vec::new();
    let mut current_type: Option<String> = None;

    for raw_line in stubs.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("export type ") {
            if let Some((lhs, rhs)) = rest.split_once('=') {
                let tname = lhs.trim().to_string();
                let rhs = rhs.trim();
                if rhs.ends_with('{') {
                    // Check intersection base like `EnhancedInputPlayerApi & {`
                    if let Some((base, _)) = rhs.split_once('&') {
                        let base_name = base.trim();
                        if !base_name.is_empty() {
                            api_inherits.push((tname.clone(), base_name.to_string()));
                        }
                    }
                    api_members.entry(tname.clone()).or_default();
                    current_type = Some(tname);
                } else {
                    current_type = None;
                }
            }
            continue;
        }
        if line == "}" {
            current_type = None;
            continue;
        }
        if let Some(ref cur) = current_type {
            if let Some((field, ty_rest)) = line.split_once(':') {
                let field = field.trim().trim_end_matches('?');
                if !field.is_empty()
                    && field
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || c == '_')
                {
                    let ty_clean = ty_rest
                        .split("--")
                        .next()
                        .unwrap_or("")
                        .trim()
                        .trim_end_matches(',')
                        .trim()
                        .to_string();
                    if cur == "ScriptContext" {
                        ctx_fields.insert(field.to_string(), ty_clean);
                    } else {
                        api_members
                            .entry(cur.clone())
                            .or_default()
                            .insert(field.to_string());
                    }
                }
            }
        }
    }

    for (child, base) in api_inherits {
        if let Some(base_set) = api_members.get(&base).cloned() {
            api_members.entry(child).or_default().extend(base_set);
        }
    }

    (ctx_fields, api_members)
}

/// Statically check a Luau script for nonexistent `ctx.<ns>` or `ctx.<ns>.<member>` SDK calls
/// against the SSOT `splax.d.luau` definitions, returning actionable `did_you_mean` hints.
pub fn validate_script_sdk_symbols(src: &str) -> Vec<ScriptSymbolDiagnostic> {
    let (ctx_fields, api_members) = parse_sdk_symbol_table();
    let top_keys: Vec<&str> = ctx_fields.keys().map(|s| s.as_str()).collect();
    let mut diags = Vec::new();

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        // Strip single-line comments `--` outside string literals
        let code = strip_luau_comment_and_strings(raw_line);
        let bytes = code.as_bytes();
        let mut pos = 0usize;
        while let Some(rel) = code[pos..].find("ctx.") {
            let start = pos + rel;
            // Ensure `ctx.` is not a suffix of another identifier like `my_ctx.`
            let prev_is_ident = start > 0
                && {
                    let b = bytes[start - 1];
                    b.is_ascii_alphanumeric() || b == b'_'
                };
            pos = start + 4;
            if prev_is_ident {
                continue;
            }
            let ns_start = pos;
            while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                pos += 1;
            }
            let ns = &code[ns_start..pos];
            if ns.is_empty() {
                continue;
            }
            let Some(ns_type) = ctx_fields.get(ns) else {
                let sugg = engine_ecs::validation::suggest_closest(ns, &top_keys, 4);
                diags.push(ScriptSymbolDiagnostic {
                    line: line_no,
                    symbol: format!("ctx.{ns}"),
                    message: format!("Unknown ScriptContext field 'ctx.{ns}'."),
                    did_you_mean: sugg,
                });
                continue;
            };
            // Skip open user dictionaries (`params`, `game_state`, `autoloads`, etc.)
            if matches!(ns, "params" | "game_state" | "autoloads") {
                continue;
            }
            if pos < bytes.len() && bytes[pos] == b'.' {
                let mem_start = pos + 1;
                let mut mem_end = mem_start;
                while mem_end < bytes.len()
                    && (bytes[mem_end].is_ascii_alphanumeric() || bytes[mem_end] == b'_')
                {
                    mem_end += 1;
                }
                let member = &code[mem_start..mem_end];
                pos = mem_end;
                if member.is_empty() {
                    continue;
                }
                if let Some(valid_set) = api_members.get(ns_type) {
                    if !valid_set.contains(member) {
                        let valid_vec: Vec<&str> = valid_set.iter().map(|s| s.as_str()).collect();
                        let sugg = engine_ecs::validation::suggest_closest(member, &valid_vec, 4);
                        diags.push(ScriptSymbolDiagnostic {
                            line: line_no,
                            symbol: format!("ctx.{ns}.{member}"),
                            message: format!(
                                "Unknown SDK method/field '{member}' on 'ctx.{ns}' ({ns_type})."
                            ),
                            did_you_mean: sugg,
                        });
                    }
                }
            }
        }
    }
    diags
}

fn strip_luau_comment_and_strings(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    let mut in_quote: Option<char> = None;
    let mut escaped = false;
    while let Some(c) = chars.next() {
        if let Some(q) = in_quote {
            out.push(' ');
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == q {
                in_quote = None;
            }
            continue;
        }
        if c == '"' || c == '\'' {
            in_quote = Some(c);
            out.push(' ');
            continue;
        }
        if c == '-' && chars.peek() == Some(&'-') {
            break;
        }
        out.push(c);
    }
    out
}

/// Generate the canonical `splax.d.luau` type definition file covering every Luau SDK API
/// and Godot-style entity/autoload lifecycle stub hook.
pub fn generate_luau_type_stubs() -> String {
    r#"--!strict
-- SplaX Engine Luau SDK Type Definitions (auto-generated by `splax script types`)
-- Do not edit manually; regenerate after upgrading the closed-source SplaX Engine.

export type Vec2 = { number }
export type Vec3 = { number }
export type ColorRgb = { number }
export type ColorRgba = { number }
export type EntityId = number
export type PlayingId = number
export type TimerId = number
export type BusHandle = number

export type TransformTable = {
    pos: Vec3?,
    rot_deg: Vec3?,
    scale: Vec3?,
}

export type RaycastHit = {
    entity: EntityId?,
    pos: Vec3,
    normal: Vec3,
    distance: number,
}

export type RaycastOptions = {
    ignore_entities: { EntityId }?,
    ignore_subtrees: { EntityId }?,
    ignore_tags: { string }?,
}

export type InputEvent = {
    kind: "key_down" | "key_up" | "mouse_down" | "mouse_up",
    key: string,
    mouse_pos: Vec2?,
}

export type WorldApi = {
    get_pos: (entity: EntityId) -> Vec3?,
    set_pos: (entity: EntityId, pos: Vec3) -> (),
    get_rot: (entity: EntityId) -> Vec3?,
    set_rot: (entity: EntityId, rot_deg: Vec3) -> (),
    get_scale: (entity: EntityId) -> Vec3?,
    set_scale: (entity: EntityId, scale: Vec3) -> (),
    set_transform: (entity: EntityId, tr: TransformTable) -> (),
    translate: (entity: EntityId, delta: Vec3) -> (),
    get_name: (entity: EntityId) -> string?,
    is_active: (entity: EntityId) -> boolean,
    set_active: (entity: EntityId, active: boolean) -> (),
    set_group_active: (tag: string, active: boolean) -> (),
    get_tags: (entity: EntityId) -> { string },
    add_tag: (entity: EntityId, tag: string) -> (),
    remove_tag: (entity: EntityId, tag: string) -> (),
    get_parent: (entity: EntityId) -> EntityId?,
    get_children: (entity: EntityId) -> { EntityId },
    set_parent: (entity: EntityId, parent: EntityId?) -> (),
    get_custom: (entity: EntityId, key: string) -> any,
    set_custom: (entity: EntityId, key: string, value: any) -> (),
    find_by_name: (name: string) -> EntityId?,
    find_by_tag: (tag: string) -> { EntityId },
    query_radius: (center: Vec3, radius: number, exclude: EntityId?) -> { EntityId },
    overlap_sphere: (center: Vec3, radius: number, exclude: EntityId?) -> { EntityId },
    raycast: (origin: Vec3, dir: Vec3, max_dist: number, opts: RaycastOptions?) -> RaycastHit?,
    sphere_cast: (origin: Vec3, dir: Vec3, max_dist: number, radius: number, opts: RaycastOptions?) -> RaycastHit?,
    probe_spring_arm: (origin: Vec3, dir: Vec3, max_dist: number, probe_radius: number, opts: { collision_mask: number?, ignore_entities: { EntityId }?, ignore_entity: EntityId? }?) -> number?,
    set_color: (entity: EntityId, color: ColorRgb, ramp_id: number?) -> (),
    flash_color: (entity: EntityId, color: ColorRgb, duration: number, ramp_id: number?) -> (),
    set_emissive: (entity: EntityId, intensity: number?, color: Vec3?) -> (),
    set_light: (entity: EntityId, intensity: number?, color: Vec3?, enabled: boolean?) -> (),
    spawn_prefab: (uri: string, overrides: { pos: Vec3?, rot_deg: Vec3?, scale: Vec3?, name: string?, ttl: number? }?) -> (),
    spawn_entity: (blueprint: { [string]: any }, ttl: number?) -> (),
    spawn_vfx_sphere: (pos: Vec3, radius: number, color: ColorRgb, ttl: number?) -> (),
    spawn_particle_burst: (name: string, pos: Vec3, color: ColorRgb, count: number?, radius: number?, ttl: number?) -> (),
    despawn: (entity: EntityId) -> (),
}

export type InputActionState = {
    event: "None" | "Started" | "Ongoing" | "Triggered" | "Completed" | "Canceled",
    triggered: boolean,
    started: boolean,
    ongoing: boolean,
    completed: boolean,
    canceled: boolean,
    value: number,
    vec2: Vec2,
    vec3: Vec3,
    elapsed_ongoing: number,
    elapsed_triggered: number,
    buffered: boolean,
    buffer_remaining: number,
}

export type InputActionEvent = {
    player_index: number,
    action: string,
    event: "Started" | "Ongoing" | "Triggered" | "Completed" | "Canceled",
    value: number,
    vec2: Vec2,
    vec3: Vec3,
    elapsed_ongoing: number,
    elapsed_triggered: number,
}

export type EnhancedInputPlayerApi = {
    action: (name: string) -> InputActionState,
    action_vec2: (name: string) -> Vec2,
    action_vec3: (name: string) -> Vec3,
    action_axis1d: (name: string) -> number,
    action_triggered: (name: string) -> boolean,
    action_started: (name: string) -> boolean,
    action_ongoing: (name: string) -> boolean,
    action_completed: (name: string) -> boolean,
    action_canceled: (name: string) -> boolean,
    action_elapsed: (name: string) -> number,
    consume_buffered: (name: string) -> boolean,
    add_context: (context: string, priority: number?) -> (),
    remove_context: (context: string) -> (),
    clear_contexts: () -> (),
    active_contexts: () -> { { name: string, priority: number } },
    active_scheme: () -> string,
    binding_display: (action: string) -> string,
    begin_rebind: (context: string, action: string, mapping_index: number?, timeout_sec: number?) -> (),
    cancel_rebind: () -> (),
    rebind_status: () -> { state: string, context: string?, action: string?, mapping_index: number?, key: string?, conflict_count: number?, timeout_sec: number? },
    save_overrides: () -> (),
    reset_overrides: () -> (),
    rumble: (low_freq: number, high_freq: number, duration_sec: number) -> (),
    stop_rumble: () -> (),
}

export type InputApi = EnhancedInputPlayerApi & {
    is_pressed: (key: string) -> boolean,
    just_pressed: (key: string) -> boolean,
    just_released: (key: string) -> boolean,
    is_action_pressed: (action: string) -> boolean,
    action_just_pressed: (action: string) -> boolean,
    action_axis: (neg_action: string, pos_action: string) -> number,
    mouse_pos: () -> Vec2,
    mouse_delta: () -> Vec2,
    mouse_pressed: (button: number | string) -> boolean,
    mouse_just_pressed: (button: number | string) -> boolean,
    mouse_wheel: () -> number,
    set_cursor_locked: (locked: boolean) -> (),
    is_cursor_locked: () -> boolean,
    was_cursor_capture_clicked: () -> boolean,
    arm_cursor_capture_on_next_click: (armed: boolean) -> (),
    screen_to_world_ray: (x: number, y: number) -> { origin: Vec3, dir: Vec3 },
    player: (index: number) -> EnhancedInputPlayerApi,
}

export type CameraApi = {
    get_pos: () -> Vec3,
    set_pose: (pos: Vec3, rot_deg: Vec3?, entity: EntityId?) -> (),
    look_at: (target: Vec3, entity: EntityId?) -> (),
    set_fov: (fov_deg: number, entity: EntityId?) -> (),
    set_active: (entity: EntityId) -> (),
    get_basis_xz: () -> { forward: Vec2, right: Vec2 },
    shake: (amplitude: number, duration: number, frequency: number?) -> (),
    world_to_screen: (world_pos: Vec3) -> Vec2?,
    set_virtual_priority: (entity: EntityId, priority: number) -> (),
    blend_to: (entity: EntityId, duration: number?, easing: string?) -> (),
    add_trauma: (amount: number) -> (),
    set_dolly: (entity: EntityId, path_t: number) -> (),
    set_virtual_pose: (entity: EntityId, eye: Vec3, target: Vec3, fov_deg: number?, roll_deg: number?) -> (),
    set_move_basis_yaw: (yaw_deg: number?) -> (),
}

export type SequenceApi = {
    play: (entity: EntityId) -> (),
    pause: (entity: EntityId) -> (),
    stop: (entity: EntityId) -> (),
    seek: (entity: EntityId, time: number) -> (),
    is_playing: (entity: EntityId) -> boolean,
    time: (entity: EntityId) -> number,
}

export type UiApi = {
    set_text: (node_id: string, text: string, canvas_entity: EntityId?) -> (),
    set_visible: (node_id: string, visible: boolean, canvas_entity: EntityId?) -> (),
    set_progress: (node_id: string, value: number, canvas_entity: EntityId?) -> (),
    set_color: (node_id: string, colors: { bg: ColorRgba?, text: ColorRgba?, fill: ColorRgba? }, canvas_entity: EntityId?) -> (),
    create_node: (parent_id: string?, node_spec: { [string]: any }, canvas_entity: EntityId?) -> (),
    remove_node: (node_id: string, canvas_entity: EntityId?) -> (),
    was_clicked: (node_id: string) -> boolean,
    inspect: (canvas_entity: EntityId?) -> { [string]: any }?,
}

export type SceneApi = {
    load: (uri: string) -> (),
    reload: () -> (),
    current: () -> string,
}

export type StorageApi = {
    save_json: (key: string, data: any) -> boolean,
    load_json: (key: string) -> any,
    exists: (key: string) -> boolean,
    delete: (key: string) -> boolean,
    list: (prefix: string?) -> { string },
}

export type DataApi = {
    load_json: (res_uri: string) -> any,
    load_ron: (res_uri: string) -> any,
}

export type BusApi = {
    emit: (topic: string, payload: any?) -> (),
    on: (topic: string, handler: (payload: any) -> ()) -> BusHandle,
    off: (handle: BusHandle) -> (),
}

export type TimerApi = {
    after: (delay_sec: number, callback: () -> ()) -> TimerId,
    every: (interval_sec: number, callback: () -> ()) -> TimerId,
    cancel: (id: TimerId) -> (),
}

export type GasApi = {
    get_attr: (entity: EntityId, attr: string) -> number?,
    set_base_attr: (entity: EntityId, attr: string, value: number) -> (),
    has_tag: (entity: EntityId, tag: string) -> boolean,
    get_active_tags: (entity: EntityId) -> { string },
    add_tag: (entity: EntityId, tag: string) -> (),
    remove_tag: (entity: EntityId, tag: string) -> (),
    apply_effect: (target: EntityId, effect: { [string]: any }, set_by_caller: { [string]: number }?) -> (),
    try_activate: (entity: EntityId, ability_id: string, target: EntityId?) -> (),
    grant_ability: (entity: EntityId, ability: { [string]: any }) -> (),
    revoke_ability: (entity: EntityId, ability_id: string) -> (),
    get_cooldown: (entity: EntityId, ability_id: string) -> number,
    can_activate: (entity: EntityId, ability_id: string) -> boolean,
    cancel_with_tags: (entity: EntityId, tags: { string }) -> (),
    send_event: (tag: string, target: EntityId?, magnitude: number?, payload: any?) -> (),
}

export type AudioApi = {
    post_event: (event_name: string, entity: EntityId?, pos: Vec3?) -> PlayingId,
    play_file: (res_uri: string, opts: { entity: EntityId?, pos: Vec3?, volume: number?, looping: boolean? }?) -> PlayingId,
    stop_playing: (playing_id: PlayingId, transition_ms: number?) -> (),
    stop_entity: (entity: EntityId) -> (),
    stop_all: () -> (),
    set_rtpc: (name: string, value: number, entity: EntityId?) -> (),
    set_switch: (group: string, state: string, entity: EntityId) -> (),
    set_state: (group: string, state: string) -> (),
    post_trigger: (trigger: string, entity: EntityId?) -> (),
    load_bank: (bank_name: string) -> (),
    set_bus: (bus_name: string, opts: { volume_db: number?, mute: boolean?, solo: boolean?, bypass_fx: boolean? }) -> (),
    backend_kind: () -> string,
    get_bus_peak_db: (bus_name: string) -> number,
}

export type BonePoseInput = {
    pos: Vec3?,
    rot_deg: Vec3?,
    rot: Vec3?,
    scale: Vec3?,
    mode: string?,
    weight: number?,
}

export type BoneWorldTransform = {
    pos: Vec3,
    rot_deg: Vec3,
    forward: Vec3,
    up: Vec3,
}

export type AnimApi = {
    play: (entity: EntityId, clip_or_state: string, crossfade: number?) -> (),
    play_layer: (entity: EntityId, layer_name: string, clip_name: string, opts: { [string]: any }?) -> (),
    stop_layer: (entity: EntityId, layer_name: string) -> (),
    set_param: (entity: EntityId, name: string, value: number | boolean) -> (),
    set_float: (name: string, value: number, entity: EntityId?) -> (),
    set_bool: (name: string, value: boolean, entity: EntityId?) -> (),
    set_int: (name: string, value: number, entity: EntityId?) -> (),
    set_trigger: (name: string, entity: EntityId?) -> (),
    set_ik_target: (entity: EntityId, ik_name: string, world_pos: Vec3, weight: number?, enabled: boolean?) -> (),
    set_aim_target: (entity: EntityId, aim_name: string, world_pos: Vec3, weight: number?, enabled: boolean?) -> (),
    set_quantize_fps: (fps: number?, entity: EntityId?) -> (),
    squash_stretch: (scale_y: number, duration: number?, entity: EntityId?) -> (),
    set_bone_pose: (entity: EntityId, bone_name: string, pose: BonePoseInput) -> boolean,
    set_pose_batch: (entity: EntityId, poses: { [string]: BonePoseInput }, default_mode: string?) -> boolean,
    clear_bone_pose: (entity: EntityId, bone_name: string?) -> (),
    get_bone_pos: (entity: EntityId, bone_name: string) -> Vec3?,
    get_bone_transform: (entity: EntityId, bone_name: string) -> BoneWorldTransform?,
    list_bones: (entity: EntityId) -> { string },
    get_socket_pos: (entity: EntityId, socket_name: string) -> Vec3?,
    get_state: (entity: EntityId?) -> string?,
    get_time: (entity: EntityId?) -> number?,
    attach_to_socket: (entity: EntityId, target_skeleton: EntityId, socket_name: string) -> (),
    detach_socket: (entity: EntityId) -> (),
}

export type CharacterState = {
    grounded: boolean,
    vx: number,
    vy: number,
    vz: number,
    speed: number,
    ground_entity: EntityId?,
    coyote_timer: number,
    jump_buffer_timer: number,
}

export type CharApi = {
    move: (entity: EntityId, dx: number, dz: number, jump: boolean?, sprint: boolean?) -> (),
    teleport: (entity: EntityId, pos: Vec3) -> (),
    state: (entity: EntityId) -> CharacterState?,
    is_grounded: (entity: EntityId) -> boolean,
    velocity: (entity: EntityId) -> Vec3?,
}

export type NavApi = {
    set_destination: (entity: EntityId, pos: Vec3) -> (),
    follow_entity: (entity: EntityId, target: EntityId, repath_dist: number?) -> (),
    set_patrol: (entity: EntityId, waypoints: { Vec3 }, loop_patrol: boolean?, wait_seconds: number?) -> (),
    stop: (entity: EntityId) -> (),
    status: (entity: EntityId) -> string,
}

export type TerrainApi = {
    sample_height: (x: number, z: number) -> number?,
    sample_biome: (x: number, z: number) -> string?,
    is_underwater: (x: number, z: number) -> boolean,
    stamp_crater: (x: number, z: number, radius: number, depth: number) -> (),
    add_trail: (x: number, z: number, channel: string, radius: number, strength: number) -> (),
}

export type ChemApi = {
    inject: (x: number, z: number, radius: number, element: string, strength: number) -> (),
    inject_fire: (x: number, z: number, radius: number, strength: number?) -> (),
    inject_water: (x: number, z: number, radius: number, strength: number?) -> (),
    inject_ice: (x: number, z: number, radius: number, strength: number?) -> (),
    inject_electricity: (x: number, z: number, radius: number, strength: number?) -> (),
    sample: (x: number, z: number) -> { [string]: number }?,
}

export type DestructMaterialInfo = {
    id: number,
    name: string,
    base_kind: string,
    color: { number },
    inner_color: { number },
    hardness: number,
    density: number,
    flammability: number,
    conductivity: number,
    meltable: boolean,
    explosive_radius: number,
    explosive_power: number,
}

export type DestructApi = {
    blast: (pos: Vec3, radius: number, power: number, entity: EntityId?) -> (),
    probe_material: (entity: EntityId, world_pos: Vec3) -> string?,
    probe_material_info: (entity: EntityId, world_pos: Vec3) -> DestructMaterialInfo?,
}

export type PaintApi = {
    stamp_decal: (entity: EntityId, world_pos: Vec3, radius: number, color: ColorRgb, roughness: number?, metallic: number?) -> (),
}

export type SpriteApi = {
    set_frame: (entity: EntityId, frame_index: number) -> (),
}

export type PcgApi = {
    compile: (entity: EntityId) -> (),
}

export type PhysicsApi = {
    apply_impulse: (pos: Vec3, impulse: Vec3, radius: number) -> (),
}

export type VolumeApi = {
    set_density: (entity: EntityId, density_scale: number) -> (),
    set_emissive: (entity: EntityId, color: { number }, intensity: number) -> (),
    set_blackbody: (entity: EntityId, temp_k: number, intensity: number) -> (),
    add_fluid_impulse: (pos: Vec3, dir: Vec3, radius: number, strength: number) -> (),
    sample_density: (pos: Vec3) -> number,
    raycast_transmittance: (from: Vec3, to: Vec3) -> (number, number, EntityId?),
    spawn_smoke: (name: string, pos: Vec3, scale: Vec3?, density: number?, ttl: number?) -> (),
}

export type SplineSample = {
    pos: Vec3,
    tangent: Vec3,
    normal: Vec3,
    binormal: Vec3,
    rot_deg: Vec3,
    distance: number,
    t: number,
    radius: number,
    width: number,
    bank_deg: number,
}

export type SplineApi = {
    length: (entity: EntityId) -> number,
    point_count: (entity: EntityId) -> number,
    sample: (entity: EntityId, dist_or_t: number, normalized: boolean?) -> SplineSample?,
    closest_point: (entity: EntityId, world_pos: Vec3) -> { pos: Vec3, distance: number, t: number, dist_sq: number, tangent: Vec3 }?,
    set_point: (entity: EntityId, index_1based: number, pos: Vec3, radius: number?, width: number?) -> (),
    add_point: (entity: EntityId, pos: Vec3, radius: number?, width: number?) -> (),
    set_follower: (entity: EntityId, opts: { speed: number?, distance: number?, enabled: boolean? }) -> (),
}

export type CurveApi = {
    eval: (easing_or_keys: string | { x1: number, y1: number, x2: number, y2: number } | { { time: number, value: number } }, t: number) -> number,
}

export type VfxApi = {
    spawn: (recipe: string, pos: Vec3, opts: { normal: Vec3?, scale: number? }?) -> (),
    stop: (handle: number) -> (),
    set_ribbon_emitting: (entity: EntityId, emitting: boolean) -> (),
}

export type ContactEmitOpts = {
    pos: Vec3,
    normal: Vec3?,
    surface_a: string?,
    surface_b: string?,
    entity_a: EntityId?,
    entity_b: EntityId?,
    kind: string?,
    impulse: number?,
    player_index: number?,
    tangent: Vec3?,
    speed: number?,
    tags: { string }?,
}

export type ContactPlanPreview = {
    matched_layer: string,
    matched_rule_index: number,
    surface_a: string,
    surface_b: string,
    kind: string,
    intensity: number,
    vfx_recipe: string?,
    audio_event: string?,
    surface_switch_group: string,
    surface_switch_state: string,
    rumble: { number }?,
    gameplay_cue: string?,
    has_contact_mark: boolean,
    custom_params: { [string]: number }?,
    tags: { string }?,
}

export type ContactApi = {
    emit: (opts: ContactEmitOpts) -> (),
    resolve_surface: (pos: Vec3, entity: EntityId?) -> string,
    preview: (opts: ContactEmitOpts) -> ContactPlanPreview?,
    mount_matrix: (layer: string, uri_or_table: string | { [string]: any }, priority: number?) -> (),
    unmount_matrix: (layer: string) -> (),
    set_rule: (layer: string, rule: { [string]: any }, priority: number?) -> (),
    set_surface_parent: (layer: string, child: string, parent: string, priority: number?) -> (),
}

export type RenderApi = {
    load_graph: (uri: string) -> (),
    set_enabled: (name: string, enabled: boolean) -> (),
    set_param: (graph: string, buffer: string, values: { number }) -> (),
    apply_lighting_preset: (uri_or_table: string | { [string]: any }) -> (),
    set_lod_bias: (bias: number) -> (),
    set_forced_lod: (level: number?) -> (),
    set_hlod_enabled: (enabled: boolean) -> (),
}

export type TextureApi = {
    create: (name: string, width: number, height: number, format: string?) -> (),
    upload_rgba8: (name: string, width: number, height: number, data: string | { number }, srgb: boolean?) -> (),
    draw_text_grid: (name: string, cols: number, rows: number, text_or_lines: string | { string }, fg: ColorRgba?, bg: ColorRgba?) -> (),
}

export type DynamicSplatPoint = {
    pos: Vec3,
    scale: Vec3?,
    rot: { number }?,
    color: ColorRgb?,
    opacity: number?,
    normal: Vec3?,
    footprint: number?,
    outline_group_id: number?,
    ramp_id: number?,
    mat_slot: number?,
}

export type SplatApi = {
    update_range: (entity: EntityId, offset: number, points: { DynamicSplatPoint }) -> (),
    set_active_count: (entity: EntityId, count: number) -> (),
}

export type DebugApi = {
    draw_line: (start: Vec3, end_pos: Vec3, color: ColorRgba?, duration: number?, category: string?) -> (),
    draw_ray: (origin: Vec3, dir: Vec3, length: number, color: ColorRgba?, duration: number?, category: string?) -> (),
    draw_arrow: (start: Vec3, end_pos: Vec3, color: ColorRgba?, duration: number?, category: string?) -> (),
    draw_box: (center: Vec3, half_extents: Vec3, color: ColorRgba?, duration: number?, category: string?) -> (),
    draw_sphere: (center: Vec3, radius: number, color: ColorRgba?, duration: number?, category: string?) -> (),
    draw_capsule: (center: Vec3, radius: number, half_height: number, color: ColorRgba?, duration: number?, category: string?) -> (),
    draw_axes: (origin: Vec3, size: number?, duration: number?, category: string?) -> (),
    draw_text_3d: (pos: Vec3, text: string, color: ColorRgba?, duration: number?, category: string?) -> (),
    clear_draw: () -> (),
    cvar_get: (name: string) -> string?,
    cvar_set: (name: string, value: boolean | number | string) -> (),
    exec: (command_line: string) -> (),
    profile_begin: (name: string) -> (),
    profile_end: (name: string?) -> (),
    stats: () -> { fps_avg: number, frame_ms_avg: number, frame_ms_p50: number, frame_ms_p95: number, frame_ms_p99: number, frame_ms_max: number, sample_count: number },
    log: (level: "trace" | "debug" | "info" | "warn" | "error", msg: string, fields: { [string]: any }?, code: string?) -> (),
    assert: (cond: boolean, msg: string?) -> boolean,
}

export type WindSample = {
    vx: number,
    vy: number,
    vz: number,
    speed: number,
    turbulence: number,
    gust: number,
}

export type WindApi = {
    sample: (x: number, y: number, z: number) -> WindSample,
    set_global: (dx: number, dy: number, dz: number, speed: number) -> (),
    set_guiding_target: (x: number, y: number, z: number, weight: number?) -> (),
    clear_guiding_target: () -> (),
    add_impulse: (x: number, y: number, z: number, dx: number, dy: number, dz: number, strength: number, radius: number?, ttl: number?) -> (),
}

export type WaterApi = {
    inject_wave: (x: number, z: number, radius: number?, amplitude: number?, dir_x: number?, dir_z: number?) -> (),
}

export type ScriptContext = {
    owner: EntityId,
    target: EntityId?,
    dt: number,
    sim_time: number,
    params: { [string]: any },
    self_state: { [string]: any },
    game_state: { [string]: any },
    log: (msg: string) -> (),
    log_debug: (msg: string) -> (),
    log_trace: (msg: string) -> (),
    warn: (msg: string) -> (),
    error: (msg: string) -> (),
    cue: (tag: string, opts: { [string]: any }?) -> (),
    commit_ability: () -> boolean,
    world: WorldApi,
    input: InputApi,
    camera: CameraApi,
    sequence: SequenceApi,
    ui: UiApi,
    scene: SceneApi,
    storage: StorageApi,
    data: DataApi,
    bus: BusApi,
    timer: TimerApi,
    gas: GasApi,
    audio: AudioApi,
    anim: AnimApi,
    char: CharApi,
    nav: NavApi,
    terrain: TerrainApi,
    chem: ChemApi,
    destruct: DestructApi,
    paint: PaintApi,
    sprite: SpriteApi,
    pcg: PcgApi,
    physics: PhysicsApi,
    volume: VolumeApi,
    spline: SplineApi,
    curve: CurveApi,
    vfx: VfxApi,
    contact: ContactApi,
    wind: WindApi,
    water: WaterApi,
    render: RenderApi,
    texture: TextureApi,
    splat: SplatApi,
    debug: DebugApi,
}

-- Godot-style Entity Behavior Script Stub Interface
export type EntityBehavior = {
    on_enter_tree: ((ctx: ScriptContext, self: { [string]: any }) -> ())?,
    on_ready: ((ctx: ScriptContext, self: { [string]: any }) -> ())?,
    on_init: ((ctx: ScriptContext, self: { [string]: any }) -> ())?,
    on_physics_tick: ((ctx: ScriptContext, self: { [string]: any }, dt: number) -> ())?,
    on_tick: ((ctx: ScriptContext, dt: number) -> ())?,
    on_frame: ((ctx: ScriptContext, self: { [string]: any }, dt: number) -> ())?,
    on_late_frame: ((ctx: ScriptContext, self: { [string]: any }, dt: number) -> ())?,
    on_input: ((ctx: ScriptContext, self: { [string]: any }, event: InputEvent) -> boolean?)?,
    on_action: ((ctx: ScriptContext, self: { [string]: any }, event: InputActionEvent) -> boolean?)?,
    on_unhandled_input: ((ctx: ScriptContext, self: { [string]: any }, event: InputEvent) -> ())?,
    on_trigger_enter: ((ctx: ScriptContext, other_id: EntityId, trigger_id: EntityId) -> ())?,
    on_trigger_stay: ((ctx: ScriptContext, other_id: EntityId, trigger_id: EntityId, dt: number) -> ())?,
    on_trigger_exit: ((ctx: ScriptContext, other_id: EntityId, trigger_id: EntityId) -> ())?,
    on_reload: ((ctx: ScriptContext, self: { [string]: any }) -> ())?,
    on_exit_tree: ((ctx: ScriptContext, self: { [string]: any }) -> ())?,
    on_destroy: ((ctx: ScriptContext, self: { [string]: any }) -> ())?,
}

-- Godot-style Project Autoload Singleton Stub Interface (persists across `ctx.scene.load`)
export type AutoloadSingleton = {
    on_ready: ((ctx: ScriptContext, self: { [string]: any }) -> ())?,
    on_physics_tick: ((ctx: ScriptContext, self: { [string]: any }, dt: number) -> ())?,
    on_late_frame: ((ctx: ScriptContext, self: { [string]: any }, dt: number) -> ())?,
    on_scene_changing: ((ctx: ScriptContext, self: { [string]: any }, next_uri: string) -> ())?,
    on_scene_loaded: ((ctx: ScriptContext, self: { [string]: any }, scene_uri: string) -> ())?,
    on_gameplay_cue: ((ctx: ScriptContext, self: { [string]: any }, cue: { [string]: any }) -> ())?,
    on_audio_cue: ((ctx: ScriptContext, self: { [string]: any }, event_name: string) -> ())?,
    on_chemistry_reaction: ((ctx: ScriptContext, self: { [string]: any }, info: { [string]: any }) -> ())?,
    on_destruct_fracture: ((ctx: ScriptContext, self: { [string]: any }, info: { [string]: any }) -> ())?,
}

-- Studio Editor Script Hook API (`scripts/editor/*.luau`)
export type RelatedAssetLink = {
    label: string,
    path: string,
    action: ("view" | "load_scene")?,
}

export type EditorHookApi = {
    open_asset: (rel_path: string, focus: boolean?) -> (),
    replace_viewer_asset: (old_rel: string, new_rel: string, focus: boolean?) -> (),
    load_scene: (uri: string) -> (),
    active_viewer_asset: () -> string?,
    open_viewer_assets: () -> { string },
    is_viewer_open: () -> boolean,
    current_scene: () -> string,
    asset_exists: (uri_or_rel: string) -> boolean,
    log: (message: string) -> (),
}

export type EditorScriptModule = {
    on_scene_loaded: ((editor: EditorHookApi, scene_uri: string) -> ())?,
    related_assets: ((editor: EditorHookApi, rel_path: string) -> { RelatedAssetLink }?)?,
}

return {}
"#
    .to_string()
}

/// Generate a `.luaurc` configuration JSON for Luau LSP / VS Code autocomplete.
pub fn generate_luaurc_json(scripts_dir: &str, extra_aliases: &BTreeMap<String, String>) -> String {
    let mut aliases = serde_json::Map::new();
    aliases.insert(
        "game".to_string(),
        serde_json::Value::String(scripts_dir.to_string()),
    );
    aliases.insert(
        "splax".to_string(),
        serde_json::Value::String(".splax/types".to_string()),
    );
    for (k, v) in extra_aliases {
        aliases.insert(k.trim_start_matches('@').to_string(), serde_json::Value::String(v.clone()));
    }
    let doc = serde_json::json!({
        "languageMode": "nonstrict",
        "lint": { "*": true },
        "aliases": aliases,
    });
    serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn luau_type_stubs_cover_all_key_sdk_namespaces() {
        let stubs = generate_luau_type_stubs();
        assert!(!stubs.trim().is_empty());
        assert!(stubs.starts_with("--!strict"));
        assert!(stubs.contains("export type ScriptContext"));
        assert!(stubs.contains("export type EntityBehavior"));
        assert!(stubs.contains("export type AutoloadSingleton"));

        for required in [
            "gas: GasApi",
            "ui: UiApi",
            "input: InputApi",
            "debug: DebugApi",
            "vfx: VfxApi",
            "sequence: SequenceApi",
            "spline: SplineApi",
            "world: WorldApi",
            "audio: AudioApi",
            "volume: VolumeApi",
            "bus: BusApi",
            "timer: TimerApi",
            "storage: StorageApi",
            "contact: ContactApi",
            "curve: CurveApi",
            "export type GasApi",
            "export type UiApi",
            "export type InputApi",
            "export type DebugApi",
            "export type VfxApi",
            "export type SequenceApi",
            "export type SplineApi",
            "export type RenderApi",
            "export type TextureApi",
            "export type SplatApi",
        ] {
            assert!(
                stubs.contains(required),
                "splax.d.luau stub missing '{required}'"
            );
        }
    }

    #[test]
    fn luaurc_json_is_valid_and_normalizes_aliases() {
        let mut extra = BTreeMap::new();
        extra.insert("@shared".to_string(), "scripts/shared".to_string());
        extra.insert("combat".to_string(), "scripts/combat".to_string());

        let raw = generate_luaurc_json("scripts", &extra);
        assert!(!raw.trim().is_empty());

        let parsed: serde_json::Value =
            serde_json::from_str(&raw).expect(".luaurc must be valid JSON");
        assert_eq!(parsed["languageMode"], serde_json::json!("nonstrict"));
        assert_eq!(parsed["lint"]["*"], serde_json::json!(true));
        assert_eq!(parsed["aliases"]["game"], serde_json::json!("scripts"));
        assert_eq!(
            parsed["aliases"]["splax"],
            serde_json::json!(".splax/types")
        );
        assert_eq!(
            parsed["aliases"]["shared"],
            serde_json::json!("scripts/shared")
        );
        assert_eq!(
            parsed["aliases"]["combat"],
            serde_json::json!("scripts/combat")
        );
    }

    #[test]
    fn validate_script_sdk_symbols_catches_typos_and_passes_valid_code() {
        let good = r#"
            local M = {}
            function M.on_tick(ctx, dt)
                local p = ctx.world.get_pos(ctx.owner)
                if ctx.input.action_triggered("Jump") then
                    ctx.audio.post_event("Play_Jump", ctx.owner)
                    ctx.game_state.jumps = (ctx.game_state.jumps or 0) + 1
                    local spd = ctx.params.move_speed or 5.0
                    -- comment mentioning ctx.world.fake_ignored()
                    ctx.log("ctx.world.in_string_ignored()")
                end
            end
            return M
        "#;
        let good_diags = validate_script_sdk_symbols(good);
        assert!(
            good_diags.is_empty(),
            "Valid Luau script should have zero SDK symbol diagnostics, got: {:?}",
            good_diags
        );

        let bad = r#"
            local M = {}
            function M.on_tick(ctx, dt)
                ctx.world.get_positon(ctx.owner)
                ctx.audoi.post_event("Play_Hit", ctx.owner)
            end
            return M
        "#;
        let bad_diags = validate_script_sdk_symbols(bad);
        assert_eq!(bad_diags.len(), 2, "Expected 2 SDK symbol errors: {:?}", bad_diags);
        assert!(bad_diags[0].did_you_mean.contains(&"get_pos".to_string()));
        assert!(bad_diags[1].did_you_mean.contains(&"audio".to_string()));
    }

    #[test]
    fn sdk_bridge_registered_namespaces_exist_in_luau_stubs() {
        let (ctx_fields, _) = parse_sdk_symbol_table();
        let bridge_src = include_str!("sdk_bridge.rs");
        // Verify every `ctx.set("<name>", ...)` namespace injected by sdk_bridge.rs is documented in splax.d.luau!
        for line in bridge_src.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("ctx.set(\"") {
                if let Some((ns, _)) = rest.split_once('"') {
                    assert!(
                        ctx_fields.contains_key(ns),
                        "sdk_bridge.rs registers `ctx.{ns}` which is missing from ScriptContext in stubs.rs!"
                    );
                }
            }
        }
    }
}
