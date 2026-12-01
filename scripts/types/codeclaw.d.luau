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

export type AbilityTaskApi = {
    wait_delay: (seconds: number) -> (),
    wait_next_tick: () -> (),
    wait_event: (tag: string) -> { [string]: any }?,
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

export type ScriptContext = {
    owner: number,
    target: number?,
    dt: number,
    sim_time: number,
    params: { [string]: any },
    world: WorldApi,
    physics: PhysicsApi,
    gas: GasApi,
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
