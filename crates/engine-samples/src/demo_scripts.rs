use engine_vfs::{AudioCueRoute, RtpcBindingDef};

/// Embedded demo Luau scripts strictly for the optional `gameplay_arena` / `audio_showcase` samples.
/// NEVER injected into standalone closed-source user projects or shipping `splax-player`!
pub const HEAL_SHRINE_LUAU: &str = r#"
local M = {}

function M.on_trigger_enter(ctx, other_id, trigger_id)
    ctx.log("HealShrine activated by #" .. tostring(other_id))
    ctx.audio.post_event("Play_HealShrine", trigger_id)
    ctx.gas.apply_effect(other_id, {
        id = "GE.ShrineHeal",
        policy = "instant",
        modifiers = {
            { attr = "Health", op = "Add", value = 25.0 },
        },
    })
    ctx.world.flash_color(other_id, {90, 255, 165}, 0.45)
    local body = ctx.world.find_by_name("PlayerKnightBody")
    if body then
        ctx.world.flash_color(body, {90, 255, 165}, 0.45)
    end
    local crystal = ctx.world.find_by_name("HealShrineCrystal")
    if crystal then
        ctx.world.flash_color(crystal, {180, 255, 220}, 0.45)
    end
end

function M.on_trigger_stay(ctx, other_id, trigger_id, dt)
    ctx.gas.apply_effect(other_id, {
        id = "GE.ShrineRegen",
        policy = "instant",
        modifiers = {
            { attr = "Health", op = "Add", value = 8.0 * dt },
        },
    })
end

function M.on_trigger_exit(ctx, other_id, trigger_id)
    ctx.log("HealShrine exited by #" .. tostring(other_id))
end

return M
"#;

pub const FIRE_TRAP_LUAU: &str = r#"
local M = {}

function M.on_trigger_enter(ctx, other_id, trigger_id)
    local pos = ctx.world.get_pos(trigger_id)
    if pos then
        ctx.chem.inject_fire(pos[1], pos[3], 1.55, 2.0)
    end
    ctx.audio.post_event("Play_Fireball", trigger_id)
    ctx.log("FireTrap ignited by #" .. tostring(other_id))
    ctx.gas.apply_effect(other_id, {
        id = "GE.FireTrapBurn",
        policy = "instant",
        modifiers = {
            { attr = "Health", op = "Add", value = -15.0 },
        },
    })
    ctx.world.flash_color(other_id, {255, 92, 48}, 0.35)
    local body = ctx.world.find_by_name("PlayerKnightBody")
    if body then
        ctx.world.flash_color(body, {255, 92, 48}, 0.35)
    end
end

return M
"#;

pub const GATE_SENSOR_LUAU: &str = r#"
local M = {}

function M.on_trigger_enter(ctx, other_id, trigger_id)
    local gate = ctx.world.find_by_name("CrystalGate")
    if gate then
        ctx.world.set_active(gate, false)
        ctx.audio.post_event("Play_GateOpen", gate)
        ctx.log("GateSensor opened CrystalGate (#" .. tostring(gate) .. ") for #" .. tostring(other_id))
    end
    local pad = ctx.world.find_by_name("GateSensorPad")
    if pad then
        ctx.world.set_color(pad, {96, 255, 175})
    end
end

function M.on_trigger_exit(ctx, other_id, trigger_id)
    ctx.log("GateSensor exited by #" .. tostring(other_id))
end

return M
"#;

/// Built-in sample Luau scripts table `(module_name, source)` registered ONLY when running showcase samples.
pub fn sample_builtin_scripts() -> &'static [(&'static str, &'static str)] {
    &[
        ("behaviors/heal_shrine", HEAL_SHRINE_LUAU),
        ("behaviors/fire_trap", FIRE_TRAP_LUAU),
        ("behaviors/gate_sensor", GATE_SENSOR_LUAU),
        (
            crate::ui_input_preset::UI_SANDBOX_HUD_MODULE,
            crate::ui_input_preset::UI_SANDBOX_HUD_LUAU,
        ),
        (
            "behaviors/infra_debug_probe",
            crate::infra_debug_preset::INFRA_DEBUG_PROBE_LUAU,
        ),
        (
            crate::snow_stoat_preset::SNOW_STOAT_PAINTER_MODULE,
            crate::snow_stoat_preset::SNOW_STOAT_PAINTER_LUAU,
        ),
    ]
}

/// Curated sample GameplayCue -> Wwise Event routing table for showcase demos (NOT hardcoded in engine core!).
pub fn sample_audio_cue_routes() -> Vec<AudioCueRoute> {
    vec![
        AudioCueRoute {
            cue_pattern: "footstep".into(),
            event_name: "Play_Footstep".into(),
            surface_switch_group: Some("Surface".into()),
        },
        AudioCueRoute {
            cue_pattern: "heal".into(),
            event_name: "Play_HealShrine".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "fire".into(),
            event_name: "Play_Fireball".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "burn".into(),
            event_name: "Play_Fireball".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "blast".into(),
            event_name: "Play_Fireball".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "frost".into(),
            event_name: "Play_FrostNova".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "freeze".into(),
            event_name: "Play_FrostNova".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "lightning".into(),
            event_name: "Play_Lightning".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "shock".into(),
            event_name: "Play_Lightning".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "gate".into(),
            event_name: "Play_GateOpen".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "sword".into(),
            event_name: "Play_SwordSlash".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "slash".into(),
            event_name: "Play_SwordSlash".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "hit".into(),
            event_name: "Play_SwordSlash".into(),
            surface_switch_group: None,
        },
        AudioCueRoute {
            cue_pattern: "bell".into(),
            event_name: "Play_Bell_Toll".into(),
            surface_switch_group: None,
        },
    ]
}

/// Curated sample RTPC bindings for Native Wwise emulation demos (replaces hardcoded RTPC names in `engine-audio`!).
pub fn sample_rtpc_bindings() -> Vec<RtpcBindingDef> {
    vec![
        RtpcBindingDef {
            rtpc_name: "MasterVolume".into(),
            target: "Master".into(),
            property: "bus_volume_db".into(),
            in_min: 0.0,
            in_max: 100.0,
            out_min: -60.0,
            out_max: 0.0,
        },
        RtpcBindingDef {
            rtpc_name: "SFXVolume".into(),
            target: "SFX".into(),
            property: "bus_volume_db".into(),
            in_min: 0.0,
            in_max: 100.0,
            out_min: -60.0,
            out_max: 0.0,
        },
        RtpcBindingDef {
            rtpc_name: "PlayerSpeed".into(),
            target: "Play_Footstep".into(),
            property: "event_pitch".into(),
            in_min: 0.0,
            in_max: 10.0,
            out_min: 0.90,
            out_max: 1.30,
        },
        RtpcBindingDef {
            rtpc_name: "FireIntensity".into(),
            target: "fire".into(),
            property: "event_volume_db".into(),
            in_min: 0.0,
            in_max: 1.0,
            out_min: -3.0,
            out_max: 3.0,
        },
    ]
}
