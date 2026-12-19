use crate::blueprint::{SampleBlueprint, spawn_sample};
use engine_core::camera::ProjectionMode;
use engine_render_config::render_settings::FootprintShape;
use engine_ecs::components::{
    CameraComp, ColliderLayerComp, CustomDataComp, DirectionalLightComp, PointLightComp,
    PrefabRefComp, ScriptComp, ScriptValue, SkyLightComp, Transform,
};
use engine_ecs::world::{GameWorld, SceneMeta};
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};
use serde_json::json;
use std::collections::BTreeMap;

/// Luau behavior script for the `infra_debug_lab` showcase preset.
/// Registered under module name `"behaviors/infra_debug_probe"`.
/// Exercises structured logging (`ctx.debug.log`), 3D debug draw (`draw_line`, `draw_sphere`,
/// `draw_box`, `draw_axes`, `draw_text_3d`), profiler scopes (`profile_begin`/`profile_end`),
/// `ctx.bus` pub/sub, and `ctx.timer.after`.
pub const INFRA_DEBUG_PROBE_LUAU: &str = r#"
local M = {}

function M.on_ready(ctx, self)
    self.tick_count = 0
    self.bus_pongs = 0

    ctx.debug.log(
        "info",
        "infra_debug_probe ready",
        { probe = "infra_debug_lab", hierarchy_levels = 3 },
        "INFRA_PROBE_READY"
    )

    -- 3D Debug Draw primitives (line, sphere, box, axes, world text)
    ctx.debug.draw_line({ 0.0, 0.5, 0.0 }, { 2.0, 2.25, -0.5 }, { 80, 235, 140, 255 }, 5.0)
    ctx.debug.draw_sphere({ 2.0, 2.25, -0.5 }, 0.45, { 95, 225, 255, 255 }, 5.0)
    ctx.debug.draw_box({ -2.2, 0.85, 0.8 }, { 0.5, 0.9, 0.5 }, { 255, 180, 64, 255 }, 5.0)
    ctx.debug.draw_axes({ 1.0, 0.5, 0.0 }, 0.75, 5.0)
    ctx.debug.draw_text_3d({ 0.0, 2.9, 0.0 }, "INFRA_DEBUG_LAB", { 255, 240, 140, 255 }, 5.0)

    -- Global topic pub/sub via ctx.bus
    ctx.bus.on("infra.ping", function(payload, c)
        self.bus_pongs = (self.bus_pongs or 0) + 1
        local seq = payload and payload.seq or 0
        c.debug.log(
            "info",
            "infra bus pong received",
            { seq = seq, pongs = self.bus_pongs },
            "INFRA_BUS_PONG"
        )
    end)

    ctx.bus.emit("infra.ping", { source = "ready", seq = 1 })

    -- One-shot timer via ctx.timer
    ctx.timer.after(0.04, function(c)
        c.bus.emit("infra.ping", { source = "timer", seq = 2 })
        c.debug.log(
            "info",
            "infra timer fired",
            { source = "timer", pongs = self.bus_pongs },
            "INFRA_TIMER_FIRED"
        )
    end)
end

function M.on_physics_tick(ctx, self, dt)
    self.tick_count = (self.tick_count or 0) + 1
    ctx.debug.profile_begin("infra_probe_tick")

    if self.tick_count == 1 then
        ctx.debug.log(
            "warn",
            "infra probe heartbeat",
            { tick = self.tick_count, dt_ms = math.floor((dt or 0.0) * 1000.0 + 0.5) },
            "INFRA_PROBE_TICK"
        )
    elseif self.tick_count == 2 then
        ctx.debug.draw_sphere({ 0.0, 0.8, 0.0 }, 0.35, { 240, 110, 210, 255 }, 4.0)
    end

    ctx.debug.profile_end("infra_probe_tick")
end

return M
"#;

/// Built-in Core Infrastructure & Debug Lab showcase preset (`infra_debug_lab`):
/// - Studio floor + directional/sky/point lighting + framed primary `CameraComp`
/// - 3-level parent-child hierarchy (`HierarchyRoot` -> `HierarchyMid` -> `HierarchyLeaf`)
///   with distinct local offsets and rotations to exercise `GlobalTransform` propagation
/// - Sibling inactive subtree (`InactiveBranchRoot` [active=false] -> `InactiveBranchChild` [active=true])
///   to exercise `EffectiveActive` cascade and collision exclusion
/// - Entities exercising `CustomDataComp`, `PrefabRefComp`, `ColliderLayerComp` (solid & non-solid/trigger-only),
///   and `ScriptComp` bound to `"behaviors/infra_debug_probe"`
pub fn preset_infra_debug_lab() -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let mut world = GameWorld::new(SceneMeta {
        name: "SplaX Core Infra & Debug Lab".to_string(),
        default_res: 0.12,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.08, 0.11, 0.19],
    });

    // 1. Studio Floor (top at y = 0.0, explicit solid ColliderLayerComp)
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabFloor".into(),
            tags: vec!["static".into(), "floor".into(), "infra_lab".into()],
            transform: Transform {
                pos: [0.0, -0.25, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [5.0, 0.25, 4.5],
                    radius: 0.04,
                },
                op: CsgOp::Union,
                modifiers: Vec::new(),
                res_override: Some(0.14),
                splat_scale: 0.92,
                anisotropy: 0.20,
                jitter: 0.14,
            }),
            material: Some(PixelMaterialComp {
                color: [78, 90, 114],
                ramp_id: 2,
                footprint: FootprintShape::Square,
                opacity: 0.98,
                roughness: 0.80,
                ..Default::default()
            }),
            collider_layer: Some(ColliderLayerComp {
                layer_bits: 0x0000_0001,
                mask_bits: 0xFFFF_FFFF,
                solid: true,
                trigger_only: false,
                affects_nav: true,
            }),
            ..Default::default()
        },
    );

    // 2. Studio Lighting + Framed Primary Camera
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SunLight".into(),
            tags: vec!["light".into(), "sun".into()],
            transform: Transform {
                pos: [4.5, 8.0, 4.0],
                rot_deg: [-48.0, 36.0, 0.0],
                scale: [1.0; 3],
            },
            directional_light: Some(DirectionalLightComp {
                color: [1.0, 0.96, 0.88],
                intensity: 1.55,
                ambient: 0.36,
                cast_shadows: true,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "LabSkyLight".into(),
            tags: vec!["light".into(), "sky".into()],
            sky_light: Some(SkyLightComp::default()),
            ..Default::default()
        },
    );

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "AccentPointLight".into(),
            tags: vec!["light".into(), "accent".into()],
            transform: Transform {
                pos: [-1.4, 2.8, 1.8],
                ..Default::default()
            },
            point_light: Some(PointLightComp {
                color: [0.45, 0.88, 1.0],
                intensity: 5.5,
                radius: 7.5,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "MainCamera".into(),
            tags: vec!["camera".into(), "main".into()],
            transform: Transform {
                pos: [5.6, 5.2, 6.0],
                rot_deg: [-32.0, 42.0, 0.0],
                scale: [1.0; 3],
            },
            camera: Some(CameraComp {
                projection: ProjectionMode::Orthographic,
                fov_y_deg: 40.0,
                ortho_half_height: 3.4,
                near: 0.1,
                far: 140.0,
                focus_distance: 9.0,
                is_primary: true,
                ..Default::default()

            }),
            ..Default::default()
        },
    );

    // 3. 3-Level Parent-Child Hierarchy (`HierarchyRoot` -> `HierarchyMid` -> `HierarchyLeaf`)
    let root_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "HierarchyRoot".into(),
            tags: vec!["hierarchy".into(), "root".into()],
            transform: Transform {
                pos: [1.0, 0.5, 0.0],
                rot_deg: [0.0, 90.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.45, 0.5, 0.45],
                },
                op: CsgOp::Union,
                res_override: Some(0.11),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [232, 132, 68],
                ramp_id: 6,
                roughness: 0.55,
                ..Default::default()
            }),
            collider_layer: Some(ColliderLayerComp::default()),
            ..Default::default()
        },
    );

    let mid_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "HierarchyMid".into(),
            tags: vec!["hierarchy".into(), "mid".into()],
            parent: Some(root_id),
            transform: Transform {
                pos: [0.0, 1.0, 1.0],
                rot_deg: [0.0, 90.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Cylinder {
                    radius: 0.32,
                    half_height: 0.42,
                },
                op: CsgOp::Union,
                res_override: Some(0.11),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [64, 210, 225],
                ramp_id: 3,
                roughness: 0.38,
                metallic: 0.25,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "HierarchyLeaf".into(),
            tags: vec!["hierarchy".into(), "leaf".into()],
            parent: Some(mid_id),
            transform: Transform {
                pos: [0.0, 0.75, 0.5],
                rot_deg: [0.0, 0.0, 0.0],
                scale: [1.0, 1.0, 1.0],
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.34 },
                op: CsgOp::Union,
                res_override: Some(0.10),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [254, 212, 82],
                ramp_id: 6,
                metallic: 0.55,
                roughness: 0.28,
                emissive_intensity: 0.45,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 4. Sibling Inactive Subtree (`InactiveBranchRoot` active=false -> `InactiveBranchChild` active=true)
    let inactive_root_id = spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "InactiveBranchRoot".into(),
            active: false,
            tags: vec!["hierarchy".into(), "inactive_branch".into()],
            transform: Transform {
                pos: [-2.5, 0.5, -1.5],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Box {
                    half_extents: [0.35, 0.35, 0.35],
                },
                op: CsgOp::Union,
                res_override: Some(0.12),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [140, 80, 160],
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "InactiveBranchChild".into(),
            active: true,
            tags: vec!["hierarchy".into(), "inactive_branch".into()],
            parent: Some(inactive_root_id),
            transform: Transform {
                pos: [0.0, 0.9, 0.0],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.28 },
                op: CsgOp::Union,
                res_override: Some(0.12),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [200, 120, 220],
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    // 5. Solid Prefab Pillar (`PrefabRefComp` + solid `ColliderLayerComp`)
    let mut pillar_overrides = BTreeMap::new();
    pillar_overrides.insert("material.color".into(), json!([96, 138, 196]));
    pillar_overrides.insert("variant".into(), json!("lab_monolith"));
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "SolidPillar".into(),
            tags: vec!["static".into(), "prefab".into(), "solid_layer".into()],
            transform: Transform {
                pos: [-2.2, 0.85, 0.8],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::RoundBox {
                    half_extents: [0.45, 0.85, 0.45],
                    radius: 0.05,
                },
                op: CsgOp::Union,
                res_override: Some(0.11),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [96, 138, 196],
                ramp_id: 2,
                roughness: 0.65,
                ..Default::default()
            }),
            prefab_ref: Some(PrefabRefComp {
                source_uri: "res://prefabs/lab_pillar.prefab.ron".into(),
                overrides: pillar_overrides,
            }),
            collider_layer: Some(ColliderLayerComp {
                layer_bits: 0x0000_0001,
                mask_bits: 0xFFFF_FFFF,
                solid: true,
                trigger_only: false,
                affects_nav: true,
            }),
            ..Default::default()
        },
    );

    // 6. Non-Solid / Trigger-Only Sensor Beacon (`ColliderLayerComp` non-solid + `CustomDataComp`)
    let mut beacon_data = BTreeMap::new();
    beacon_data.insert("zone".into(), json!("infra_debug_lab"));
    beacon_data.insert("security_tier".into(), json!(2));
    beacon_data.insert("sensor_active".into(), json!(true));
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "GhostSensorBeacon".into(),
            tags: vec!["sensor".into(), "non_solid_layer".into()],
            transform: Transform {
                pos: [-1.1, 0.55, -1.2],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.36 },
                op: CsgOp::Union,
                res_override: Some(0.11),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [92, 232, 168],
                ramp_id: 1,
                emissive_intensity: 0.65,
                ..Default::default()
            }),
            collider_layer: Some(ColliderLayerComp {
                layer_bits: 0x0000_0004,
                mask_bits: 0x0000_0001,
                solid: false,
                trigger_only: true,
                affects_nav: false,
            }),
            custom_data: Some(CustomDataComp {
                values: beacon_data,
            }),
            ..Default::default()
        },
    );

    // 7. Scripted Debug Probe (`ScriptComp` -> "behaviors/infra_debug_probe" + `CustomDataComp`)
    let mut probe_params = BTreeMap::new();
    probe_params.insert("lab_id".into(), ScriptValue::String("infra_lab_v1".into()));
    probe_params.insert("probe_scale".into(), ScriptValue::Number(1.0));
    let mut probe_custom = BTreeMap::new();
    probe_custom.insert("role".into(), json!("telemetry_probe"));
    spawn_sample(
        &mut world,
        SampleBlueprint {
            name: "InfraDebugProbe".into(),
            tags: vec!["probe".into(), "scripted".into()],
            transform: Transform {
                pos: [0.0, 0.45, 0.4],
                ..Default::default()
            },
            sdf: Some(ProceduralSdfComp {
                shape: SdfShape::Sphere { radius: 0.30 },
                op: CsgOp::Union,
                res_override: Some(0.10),
                ..Default::default()
            }),
            material: Some(PixelMaterialComp {
                color: [238, 92, 184],
                ramp_id: 5,
                emissive_intensity: 0.8,
                ..Default::default()
            }),
            script: Some(ScriptComp {
                script_path: "behaviors/infra_debug_probe".into(),
                enabled: true,
                params: probe_params,
            }),
            custom_data: Some(CustomDataComp {
                values: probe_custom,
            }),
            ..Default::default()
        },
    );

    world.rebuild_children_and_transforms();
    world
}
