--!strict
-- CodeClaw Engine — Luau Scripting & Unreal GAS Gameplay Framework Type Definitions

export type Vec3 = { number }
export type RgbColor = { number }

export type GameplayEffectModifierSpec = {
    attr: string,
    op: "Add" | "Multiply" | "Divide" | "Override",
    value: number?,
    source_attr: string?,
    coeff: number?,
    bias: number?,
    use_target: boolean?,
    set_by_caller: string?,
    custom_calc: string?,
}

export type GameplayEffectSpec = {
    id: string,
    policy: "Instant" | "Infinite" | { Duration: number }?,
    duration: number?,
    period: number?,
    execute_periodic_on_apply: boolean?,
    stacking: "None" | "AggregateBySource" | "AggregateByTarget"?,
    max_stacks: number?,
    refresh_duration_on_stack: boolean?,
    reset_period_on_stack: boolean?,
    modifiers: { GameplayEffectModifierSpec }?,
    granted_tags: { string }?,
    asset_tags: { string }?,
    application_required_tags: { string }?,
    application_blocked_tags: { string }?,
    ongoing_required_tags: { string }?,
    remove_effects_with_tags: { string }?,
    cues: { string }?,
}

export type GameplayEventTable = {
    tag: string,
    instigator: number,
    target: number,
    magnitude: number,
    payload: any,
}

export type AbilityTaskApi = {
    wait_delay: (seconds: number) -> (),
    wait_next_tick: () -> (),
    wait_event: (tag: string) -> GameplayEventTable?,
    wait_anim_notify: (tag: string) -> GameplayEventTable?,
    wait_tag_added: (target_id: number, tag: string) -> (),
    wait_tag_removed: (target_id: number, tag: string) -> (),
}

export type WorldApi = {
    get_pos: (entity_id: number) -> Vec3?,
    set_pos: (entity_id: number, pos: Vec3) -> (),
    translate: (entity_id: number, delta: Vec3) -> (),
    set_active: (entity_id: number, active: boolean) -> (),
    get_color: (entity_id: number) -> (RgbColor?, number?),
    set_color: (entity_id: number, rgb: RgbColor, ramp_id: number?) -> (),
    flash_color: (entity_id: number, rgb: RgbColor, duration: number?, ramp_id: number?) -> (),
    find_by_name: (name: string) -> number?,
    find_by_tag: (tag: string) -> { number },
    query_radius: (origin: Vec3, radius: number, exclude_id: number?) -> { number },
    spawn_particle_burst: (name: string, pos: Vec3, rgb: RgbColor, count: number?, radius: number?, ttl: number?) -> (),
    despawn: (entity_id: number) -> (),
}

export type PhysicsApi = {
    apply_impulse: (pos: Vec3, impulse: Vec3, radius: number) -> (),
}

export type GasApi = {
    get_attr: (entity_id: number, attr_name: string) -> number?,
    get_base_attr: (entity_id: number, attr_name: string) -> number?,
    has_tag: (entity_id: number, tag: string) -> boolean,
    add_tag: (entity_id: number, tag: string) -> (),
    remove_tag: (entity_id: number, tag: string) -> (),
    apply_effect: (target_id: number, effect: GameplayEffectSpec, set_by_caller: { [string]: number }?) -> (),
    activate: (entity_id: number, ability_id: string, target_id: number?) -> (),
    cancel_with_tags: (entity_id: number, tags: { string }) -> (),
    send_event: (target_id: number, tag: string, magnitude: number?, payload: { [string]: any }?) -> (),
}

export type InputApi = {
    is_pressed: (key: string) -> boolean,
    just_pressed: (key: string) -> boolean,
}

export type AnimLayerOptions = {
    mask: { string }?,
    mode: "override" | "additive"?,
    blend_in: number?,
    blend_out: number?,
    looping: boolean?,
}

export type AnimApi = {
    play: (clip_or_state: string, crossfade: number?, entity_id: number?) -> (),
    play_layer: (layer_name: string, clip_name: string, opts: AnimLayerOptions?, entity_id: number?) -> (),
    stop_layer: (layer_name: string, entity_id: number?) -> (),
    set_float: (param: string, value: number, entity_id: number?) -> (),
    set_bool: (param: string, value: boolean, entity_id: number?) -> (),
    set_int: (param: string, value: number, entity_id: number?) -> (),
    set_trigger: (param: string, entity_id: number?) -> (),
    set_ik_target: (ik_name: string, target_world: Vec3, weight: number?, enabled: boolean?, entity_id: number?) -> (),
    set_quantize_fps: (fps: number?, entity_id: number?) -> (),
    squash_stretch: (scale_y: number, duration: number?, entity_id: number?) -> (),
    get_state: (entity_id: number?) -> string?,
    get_time: (entity_id: number?) -> number?,
}

export type Vec3Table = { [number]: number, x: number, y: number, z: number }
export type FlowVec2 = { [number]: number, x: number, z: number }

export type TerrainSample = {
    pos: Vec3,
    height: number,
    normal: Vec3,
    slope_deg: number,
    biome_id: number,
    biome_name: string,
    water_depth: number,
    is_underwater: boolean,
    flow: { number },
}

export type TerrainApi = {
    get_height: (x: number, z: number) -> number?,
    get_normal: (x: number, z: number) -> Vec3Table?,
    get_biome: (x: number, z: number) -> string?,
    is_underwater: (x: number, z: number) -> boolean,
    get_flow: (x: number, z: number) -> FlowVec2,
    sample: (x: number, z: number) -> TerrainSample?,
    stamp_crater: (x: number, z: number, radius: number, depth: number) -> (),
    add_trail: (x: number, z: number, channel: ("print" | "press" | "ripple")?, radius: number?, strength: number?) -> (),
}

export type ChemCell = {
    temperature: number,
    moisture: number,
    fuel: number,
    burn: number,
    char_ash: number,
    charge: number,
    oil: number,
    frost: number,
}

export type ChemSample = {
    in_bounds: boolean,
    pos_xz: { number },
    cell: ChemCell,
    updraft_y: number,
    wind_xz: { number },
    active_status_tags: { string },
}

export type ChemApi = {
    sample: (x: number, z: number) -> ChemSample?,
    get_temp: (x: number, z: number) -> number?,
    get_moisture: (x: number, z: number) -> number,
    get_burn: (x: number, z: number) -> number,
    get_frost: (x: number, z: number) -> number,
    get_charge: (x: number, z: number) -> number,
    inject: (x: number, z: number, element: string, radius: number?, strength: number?) -> (),
    inject_fire: (x: number, z: number, radius: number?, strength: number?) -> (),
    inject_water: (x: number, z: number, radius: number?, strength: number?) -> (),
    inject_oil: (x: number, z: number, radius: number?, strength: number?) -> (),
    inject_frost: (x: number, z: number, radius: number?, strength: number?) -> (),
    inject_electricity: (x: number, z: number, radius: number?, strength: number?) -> (),
}

export type DestructApi = {
    get_integrity: (entity_id: number) -> number?,
    remaining_voxels: (entity_id: number) -> number?,
    blast: (pos: Vec3, radius: number, power: number?, entity_id: number?) -> (),
}

export type PcgApi = {
    get_seed: () -> number?,
}

export type ScriptContext = {
    owner: number,
    target: number?,
    dt: number,
    sim_time: number,
    params: { [string]: any },
    world: WorldApi,
    physics: PhysicsApi,
    gas: GasApi,
    anim: AnimApi,
    terrain: TerrainApi,
    chem: ChemApi,
    destruct: DestructApi,
    pcg: PcgApi,
    input: InputApi,
    log: (msg: string) -> (),
    warn: (msg: string) -> (),
    cue: (cue_tag: string, payload: { [string]: any }?) -> (),
}

export type AbilityContext = ScriptContext & {
    ability_id: string,
    task: AbilityTaskApi,
    commit_ability: () -> (boolean, string?),
}

export type GameplayCueEventTable = {
    cue_tag: string,
    op: "on_active" | "while_active" | "executed" | "removed",
    source_entity: number,
    target_entity: number,
    magnitude: number,
    position: Vec3?,
    payload: { [string]: any },
}
