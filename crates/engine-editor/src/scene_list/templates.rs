//! Starter templates for creating new editable scenes in SplaX Studio.

use crate::i18n::t;
use engine_ecs::components::{CameraComp, DirectionalLightComp, SkyLightComp, Transform};
use engine_ecs::world::{EntityBlueprint, GameWorld, SceneMeta};
use engine_render_config::render_settings::FootprintShape;
use engine_splat::sdf::{CsgOp, SdfShape};
use engine_splat::{PixelMaterialComp, ProceduralSdfComp};

/// Starter templates available when creating a brand-new scene in SplaX Studio.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum NewSceneTemplate {
    /// Starter stage with MainCamera, SunLight, SkyLight, and a 20m x 20m neutral ground slab.
    #[default]
    BasicLitStage,
    /// Level blockout starter with 60m x 60m greybox ground, lighting, and a 1.8m human scale dummy.
    WhiteboxLevel,
    /// Minimal empty scene containing only MainCamera and ambient SkyLight.
    Empty,
}

impl NewSceneTemplate {
    pub const ALL: &'static [Self] = &[Self::BasicLitStage, Self::WhiteboxLevel, Self::Empty];

    pub fn label(self) -> &'static str {
        match self {
            Self::BasicLitStage => t("scene_list.tpl.basic_lit_label") /* Basic Lit Stage (Recommended) */,
            Self::WhiteboxLevel => t("scene_list.tpl.whitebox_label") /* Whitebox Level Starter */,
            Self::Empty => t("scene_list.tpl.empty_label") /* Empty Scene */,
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::BasicLitStage => t("scene_list.tpl.basic_lit_desc") /* MainCamera + SunLight + SkyLight + 20m neutral ground floor — ready to edit immediately. */,
            Self::WhiteboxLevel => t("scene_list.tpl.whitebox_desc") /* 60m greybox ground + 1.8m human scale reference + neutral daylight — tailored for blockout layout. */,
            Self::Empty => t("scene_list.tpl.empty_desc") /* Minimal MainCamera + ambient SkyLight with zero geometry. */,
        }
    }
}

/// Construct a clean, ready-to-edit `GameWorld` from the chosen `NewSceneTemplate`.
pub fn build_new_scene_world(scene_name: &str, template: NewSceneTemplate) -> GameWorld {
    engine_scene::plugins::ensure_builtin_components_registered();
    let trimmed = scene_name.trim();
    let final_name = if trimmed.is_empty() {
        "UntitledScene".to_string()
    } else {
        trimmed.to_string()
    };

    let mut world = GameWorld::new(SceneMeta {
        name: final_name,
        default_res: 0.11,
        default_palette: Some("Endesga-32".to_string()),
        background: [0.12, 0.16, 0.24],
    });

    // Main Camera
    let (cam_pos, cam_rot) = match template {
        NewSceneTemplate::WhiteboxLevel => ([18.0, 14.0, 18.0], [-32.0, 45.0, 0.0]),
        _ => ([9.0, 7.0, 9.0], [-32.0, 45.0, 0.0]),
    };
    world.spawn_blueprint(
        EntityBlueprint {
            name: "MainCamera".into(),
            tags: vec!["camera".into(), "main".into()],
            transform: Transform {
                pos: cam_pos,
                rot_deg: cam_rot,
                scale: [1.0; 3],
            },
            ..Default::default()
        }
        .with_comp(
            "camera",
            &CameraComp {
                is_primary: true,
                ..Default::default()
            },
        ),
    );

    // SkyLight (present in all templates so placed actors are always visible)
    world.spawn_blueprint(
        EntityBlueprint {
            name: "SkyLight".into(),
            tags: vec!["light".into(), "sky".into()],
            transform: Transform {
                pos: [0.0, 10.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        }
        .with_comp("sky_light", &SkyLightComp::default()),
    );

    match template {
        NewSceneTemplate::Empty => {}
        NewSceneTemplate::BasicLitStage => {
            world.spawn_blueprint(
                EntityBlueprint {
                    name: "SunLight".into(),
                    tags: vec!["light".into(), "sun".into()],
                    transform: Transform {
                        pos: [6.0, 12.0, 6.0],
                        rot_deg: [-52.0, 38.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp("directional_light", &DirectionalLightComp::default()),
            );
            world.spawn_blueprint(
                EntityBlueprint {
                    name: "GroundFloor".into(),
                    tags: vec!["ground".into(), "whitebox".into()],
                    transform: Transform {
                        pos: [0.0, -0.2, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::RoundBox {
                            half_extents: [10.0, 0.2, 10.0],
                            radius: 0.03,
                        },
                        op: CsgOp::Union,
                        res_override: Some(0.22),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [176, 180, 188],
                        roughness: 0.85,
                        metallic: 0.0,
                        footprint: FootprintShape::HardDisc,
                        ..Default::default()
                    },
                ),
            );
        }
        NewSceneTemplate::WhiteboxLevel => {
            world.spawn_blueprint(
                EntityBlueprint {
                    name: "SunLight".into(),
                    tags: vec!["light".into(), "sun".into()],
                    transform: Transform {
                        pos: [12.0, 24.0, 12.0],
                        rot_deg: [-50.0, 40.0, 0.0],
                        scale: [1.0; 3],
                    },
                    ..Default::default()
                }
                .with_comp("directional_light", &DirectionalLightComp::default()),
            );
            world.spawn_blueprint(
                EntityBlueprint {
                    name: "WhiteboxGround".into(),
                    tags: vec!["ground".into(), "whitebox".into()],
                    transform: Transform {
                        pos: [0.0, -0.25, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::RoundBox {
                            half_extents: [30.0, 0.25, 30.0],
                            radius: 0.04,
                        },
                        op: CsgOp::Union,
                        res_override: Some(0.45),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [168, 173, 182],
                        roughness: 0.88,
                        metallic: 0.0,
                        footprint: FootprintShape::HardDisc,
                        ..Default::default()
                    },
                ),
            );
            world.spawn_blueprint(
                EntityBlueprint {
                    name: "ScaleRef_Human_1.8m".into(),
                    tags: vec!["whitebox".into(), "reference".into(), "scale_ref".into()],
                    transform: Transform {
                        pos: [0.0, 0.9, 0.0],
                        ..Default::default()
                    },
                    ..Default::default()
                }
                .with_comp(
                    "sdf",
                    &ProceduralSdfComp {
                        shape: SdfShape::Capsule {
                            radius: 0.24,
                            half_height: 0.66,
                        },
                        op: CsgOp::Union,
                        res_override: Some(0.08),
                        ..Default::default()
                    },
                )
                .with_comp(
                    "material",
                    &PixelMaterialComp {
                        color: [236, 134, 52],
                        roughness: 0.65,
                        metallic: 0.0,
                        footprint: FootprintShape::HardDisc,
                        ..Default::default()
                    },
                ),
            );
        }
    }

    world.rebuild_children_and_transforms();
    world
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::scene_doc::SceneDoc;

    #[test]
    fn new_scene_templates_produce_valid_roundtrip_worlds() {
        for &tpl in NewSceneTemplate::ALL {
            let world = build_new_scene_world("TestLevel", tpl);
            assert_eq!(world.meta.name, "TestLevel");
            assert!(
                world.entity_count() >= 2,
                "Template {tpl:?} must spawn at least MainCamera + SkyLight"
            );
            let doc = SceneDoc::from_world(&world);
            let roundtrip = doc.to_world();
            assert_eq!(roundtrip.entity_count(), world.entity_count());
        }
    }
}
