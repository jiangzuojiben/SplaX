use crate::i18n::{footprint_shape_label, lit_edge_mode_label, material_dither_rule_label, normal_map_space_label, projection_mode_label, semantic_motion_kind_label, vol_stylize_label, t, tf};
use crate::inspector::{ComponentEditOut, ComponentInspector, InspectorUiState};
use crate::living_world_tools::{CHEM_BRUSH_ELEMENTS, element_label, element_ring_color};
use engine_anim::{AnimParamValue, AnimPlayerComp, BoneDef, BoneSocketComp, SkeletonComp, SkeletonRig};
use engine_audio::{
    AttenuationModel, AudioBackendKind, AudioBankComp, AudioEffectDef, AudioListenerComp,
    AudioReverbPreset, AudioRoomComp, AudioRoomShape, AudioSourceComp, AudioStreamSource,
    FilterMode, SynthPreset,
};
use engine_chemistry::{ElementKind, EnvironmentFieldComp};
use engine_element::{ElementBrushComp, ElementType, ElementalComp, SplatElementZone, WeightClass};
use engine_command::command::EngineCommand;
use engine_core::camera::ProjectionMode;
use engine_render_config::render_ext::VideoSourceKind;
use engine_render_config::render_settings::{
    AnimMode, FootprintShape, NormalMapProjection, NormalMapSpace, SemanticMotionKind,
    VolumeStylizeMode,
};
use engine_destruct::{
    AnchorPolicy, DestructibleVoxelComp, MAX_VOLUME_DIM, VoxelMaterialDef, VoxelMaterialKind,
    VoxelRecipe, VoxelVolume, derive_inner_color, voxel::sanitize_voxel_size,
};
use engine_ecs::components::{
    CameraComp, ClothPinMode, ClothSheetComp, ColliderLayerComp, CsgGroupComp, CustomDataComp,
    CustomRenderPassComp, DirectionalLightComp, DynamicSplatComp, EntityId, ForceFieldComp,
    ForceFieldKind, MpmBodyComp, MpmMaterialKind, ParticleVolumeComp, PointLightComp,
    PrefabRefComp, ProceduralAnimComp, RectLightComp, ScriptComp, ScriptValue, SkyLightComp,
    SkyLightMode, SplatAssetRefComp, SpotLightComp, Transform,
    VideoSourceComp,
};
use engine_volume::{VolumeComp, VolumeProceduralShape, VolumeSourceKind};
use engine_ui::{UiAnchor, UiCanvasComp, UiNode};
use engine_ecs::world::{EntityBlueprint, EntityPatch};
use engine_gameplay::{
    CharacterControlMode, CharacterControllerComp, NavAgentComp, NavGoal, NavGridComp,
    NavPathStatus, OffMeshLink, TriggerShape, TriggerVolumeComp,
};
use engine_gas::{AbilityDef, AbilitySpec, AbilitySystemComp, GameplayTag};
use engine_pcg::{PcgNode, PcgWorldComp, default_whittaker_palette};
use engine_scene::scene_doc::{
    camera_transform_and_comp_from_orbit, sun_angles_from_transform, transform_with_sun_angles,
};
use engine_splat::paint::{
    MAX_PAINT_PALETTE, PaintMaterialPreset, PaintOp, SplatPaintLayerComp,
};
use engine_splat::sdf::{CsgOp, MAX_SDF_MODIFIERS, SdfAxis, SdfModifier, SdfShape};
use engine_splat::sprite_extrude::{BuiltInSprite, SpriteExtrudeComp, SpriteExtrudeProfile};
use engine_splat::{
    CustomNormalMapComp, MaterialPaletteComp, MaterialPaletteMode, PixelMaterialComp,
    ProceduralSdfComp, SemanticMotionComp, SemanticMotionRule, ShadingModel,
};
use engine_terrain::{TerrainComp, TerrainSpline, TerrainSplineKind};
use glam::Vec3;
use std::sync::OnceLock;

pub fn registered_component_inspectors() -> &'static [Box<dyn ComponentInspector>] {
    static REGISTRY: OnceLock<Vec<Box<dyn ComponentInspector>>> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        vec![
            Box::new(TransformInspector),
            Box::new(SplatAssetRefInspector),
            Box::new(CsgGroupInspector),
            Box::new(ProceduralSdfInspector),
            Box::new(ParticleVolumeInspector),
            Box::new(ClothSheetInspector),
            Box::new(PixelMaterialInspector),
            Box::new(MaterialPaletteInspector),
            Box::new(CustomNormalMapInspector),
            Box::new(SemanticMotionInspector),
            Box::new(ProceduralAnimInspector),
            Box::new(MpmBodyInspector),
            Box::new(ForceFieldInspector),
            Box::new(DirectionalLightInspector),
            Box::new(PointLightInspector),
            Box::new(SpotLightInspector),
            Box::new(RectLightInspector),
            Box::new(SkyLightInspector),
            Box::new(CameraInspector),
            Box::new(AbilitySystemInspector),
            Box::new(ScriptInspector),
            Box::new(SkeletonInspector),
            Box::new(AnimPlayerInspector),
            Box::new(BoneSocketInspector),
            Box::new(TerrainInspector),
            Box::new(PcgWorldInspector),
            Box::new(EnvironmentFieldInspector),
            Box::new(DestructibleVoxelInspector),
            Box::new(SplatPaintLayerInspector),
            Box::new(SpriteExtrudeInspector),
            Box::new(CharacterControllerInspector),
            Box::new(TriggerVolumeInspector),
            Box::new(NavGridInspector),
            Box::new(NavAgentInspector),
            Box::new(AudioListenerInspector),
            Box::new(AudioSourceInspector),
            Box::new(AudioRoomInspector),
            Box::new(AudioBankInspector),
            Box::new(CustomDataInspector),
            Box::new(PrefabRefInspector),
            Box::new(ColliderLayerInspector),
            Box::new(UiCanvasInspector),
            Box::new(VolumeInspector),
            Box::new(PlayerInputInspector),
            Box::new(SplineInspector),
            Box::new(SplineFollowerInspector),
            Box::new(SplineSweepInspector),
            Box::new(VfxEmitterInspector),
            Box::new(RibbonTrailInspector),
            Box::new(SurfaceMaterialInspector),
            Box::new(VirtualCameraInspector),
            Box::new(CameraBrainInspector),
            Box::new(SequencerInspector),
            Box::new(WindFieldInspector),
            Box::new(WindMotorInspector),
            Box::new(WindResponderInspector),
            Box::new(WaterBodyInspector),
            Box::new(BuoyancyInspector),
            Box::new(VideoSourceInspector),
            Box::new(CustomRenderPassInspector),
            Box::new(DynamicSplatInspector),
            Box::new(VegetationInspector),
            Box::new(GeoFormInspector),
            Box::new(ArchBuildInspector),
            Box::new(CableAndClothInspector),
            Box::new(ElementalInspector),
            Box::new(ElementBrushInspector),
        ]
    })
}

// ─────────────────────────── 1. Transform ───────────────────────────

struct TransformInspector;

impl ComponentInspector for TransformInspector {
    fn type_id(&self) -> &'static str {
        "transform"
    }
    fn title(&self) -> &'static str {
        "Transform"
    }
    fn icon(&self) -> &'static str {
        "✥"
    }
    fn removable(&self) -> bool {
        false
    }
    fn is_present(&self, _bp: &EntityBlueprint) -> bool {
        true
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default()
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default()
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let mut tf = bp.transform;
        let mut changed = false;

        egui::Grid::new(("ue5_transform_grid", id.0))
            .num_columns(3)
            .spacing([6.0, 4.0])
            .show(ui, |ui| {
                // Location
                ui.label(
                    egui::RichText::new(t("inspector.transform.location") /* Location */)
                        .size(11.5)
                        .color(crate::theme::TEXT_MUTED),
                );
                ui.horizontal(|ui| {
                    changed |= drag_vec3_ue5(ui, &mut tf.pos, 0.04);
                });
                let pos_dirty = tf.pos != [0.0, 0.0, 0.0];
                if ui
                    .add_enabled(
                        pos_dirty,
                        egui::Button::new(egui::RichText::new("↺").size(11.0))
                            .frame(false),
                    )
                    .on_hover_text(t("inspector.transform.reset_location_0_0_0") /* Reset Location to (0, 0, 0) */)
                    .clicked()
                {
                    tf.pos = [0.0, 0.0, 0.0];
                    changed = true;
                }
                ui.end_row();

                // Rotation
                ui.label(
                    egui::RichText::new(t("inspector.transform.rotation") /* Rotation */)
                        .size(11.5)
                        .color(crate::theme::TEXT_MUTED),
                );
                ui.horizontal(|ui| {
                    changed |= drag_vec3_ue5(ui, &mut tf.rot_deg, 1.0);
                });
                let rot_dirty = tf.rot_deg != [0.0, 0.0, 0.0];
                if ui
                    .add_enabled(
                        rot_dirty,
                        egui::Button::new(egui::RichText::new("↺").size(11.0))
                            .frame(false),
                    )
                    .on_hover_text(t("inspector.transform.reset_rotation_0_0_0") /* Reset Rotation to (0, 0, 0) */)
                    .clicked()
                {
                    tf.rot_deg = [0.0, 0.0, 0.0];
                    changed = true;
                }
                ui.end_row();

                // Scale
                ui.label(
                    egui::RichText::new(t("inspector.transform.scale") /* Scale */)
                        .size(11.5)
                        .color(crate::theme::TEXT_MUTED),
                );
                ui.horizontal(|ui| {
                    changed |= drag_vec3_ue5(ui, &mut tf.scale, 0.02);
                });
                let scl_dirty = tf.scale != [1.0, 1.0, 1.0];
                if ui
                    .add_enabled(
                        scl_dirty,
                        egui::Button::new(egui::RichText::new("↺").size(11.0))
                            .frame(false),
                    )
                    .on_hover_text(t("inspector.transform.reset_scale_1_1_1") /* Reset Scale to (1, 1, 1) */)
                    .clicked()
                {
                    tf.scale = [1.0, 1.0, 1.0];
                    changed = true;
                }
                ui.end_row();
            });

        ui.add_space(2.0);
        ui.horizontal(|ui| {
            if ui.small_button(t("common.reset_all") /* Reset All */).clicked() {
                tf = Transform::default();
                changed = true;
            }
            if bp.parent.is_some() {
                if let Some(wp) = world_pos {
                    ui.weak(crate::i18n::tf("inspector.transform.world_x_y_z", &[("x", &format!("{:.2}", wp.x)), ("y", &format!("{:.2}", wp.y)), ("z", &format!("{:.2}", wp.z))]) /* World: ({x}, {y}, {z}) */);
                }
            }
        });

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch {
                    transform: Some(tf),
                    ..Default::default()
                }),
                coalesce_key: Some(format!("tr:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 2. Splat Asset Ref ───────────────────────────

struct SplatAssetRefInspector;

impl ComponentInspector for SplatAssetRefInspector {
    fn type_id(&self) -> &'static str {
        "splat_asset_ref"
    }
    fn title(&self) -> &'static str {
        "Splat Asset Ref"
    }
    fn icon(&self) -> &'static str {
        "📦"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("splat_asset")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("splat_asset", &(SplatAssetRefComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("splat_asset")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut sa) = bp.get_comp::<SplatAssetRefComp>("splat_asset") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let mut discrete = false;
        let mut mat_footprint_override: Option<FootprintShape> = None;
        ui.label(tf("inspector.splat_asset_ref.asset_id_asset", &[("asset", &sa.asset.0)]) /* Asset ID: #{asset} */);
        if let Some(ref uri) = sa.source_uri {
            ui.small(format!("URI: {uri}"));
        } else {
            ui.small(t("inspector.splat_asset_ref.no_external_file_attached") /* No external file attached */);
        }
        ui.horizontal(|ui| {
            if ui
                .button(t("inspector.splat_asset_ref.browse_3d_3dgs") /* 📂 Browse 3D / 3DGS... */)
                .on_hover_text(t("inspector.splat_asset_ref.attach_glb_gltf_obj_stl") /* Attach .glb, .gltf, .obj, .stl, .vox, .spz, .compressed.ply, .ply, .splat, .bin, .spxg2, or .fbx */)
                .clicked()
            {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter(
                        t("inspector.splat_asset_ref.n_3d_3dgs_assets") /* 3D & 3DGS Assets */,
                        &[
                            "glb", "gltf", "obj", "stl", "vox", "spz", "gsz", "ply", "splat",
                            "bin", "spxg2", "fbx",
                        ],
                    )
                    .pick_file()
                {
                    sa.asset = engine_render_config::render_settings::AssetId::INVALID;
                    sa.source_uri = Some(p.display().to_string());
                    changed = true;
                    discrete = true;
                }
            }
            if let Some(ref uri) = sa.source_uri {
                if ui
                    .button(t("inspector.splat_asset_ref.re_import") /* 🔄 Re-import */)
                    .on_hover_text(t("inspector.splat_asset_ref.invalidate_cache_reload_this_asset") /* Invalidate cache and reload this asset from disk with current import settings */)
                    .clicked()
                {
                    ui_state.pending_reimport_uri = Some(uri.clone());
                }
            }
            ui.menu_button(t("inspector.splat_asset_ref.export") /* 💾 Export ▾ */, |ui| {
                use engine_assets::codecs::{AssetFormat, GltfExportMode};
                let choices: &[(&str, AssetFormat, Option<GltfExportMode>, &str, &str)] = &[
                    (
                        t("inspector.splat_asset_ref.splax_spxg_v2_streamable_spxg2") /* SplaX SPXG v2 Streamable (.spxg2) */,
                        AssetFormat::SpxgV2,
                        None,
                        "spxg2",
                        "SPXG v2 (.spxg2)",
                    ),
                    (
                        t("inspector.splat_asset_ref.gltf_binary_surface_nets_watertight") /* glTF Binary — Surface Nets Watertight Mesh (.glb) */,
                        AssetFormat::Glb,
                        Some(GltfExportMode::SurfaceNetsMesh),
                        "glb",
                        "glTF Binary (.glb)",
                    ),
                    (
                        t("inspector.splat_asset_ref.gltf_binary_triangle_mesh_glb") /* glTF Binary — Triangle Mesh (.glb) */,
                        AssetFormat::Glb,
                        Some(GltfExportMode::TriangleMesh),
                        "glb",
                        "glTF Binary (.glb)",
                    ),
                    (
                        t("inspector.splat_asset_ref.gltf_binary_khr_gaussian_splatting") /* glTF Binary — KHR_gaussian_splatting (.glb) */,
                        AssetFormat::Glb,
                        Some(GltfExportMode::GaussianSplat),
                        "glb",
                        "glTF Binary (.glb)",
                    ),
                    (
                        t("inspector.splat_asset_ref.gltf_binary_khr_gs_spz") /* glTF Binary — KHR_gs + SPZ v3 (.glb) */,
                        AssetFormat::Glb,
                        Some(GltfExportMode::GaussianSplatSpz),
                        "glb",
                        "glTF Binary (.glb)",
                    ),
                    (
                        t("inspector.splat_asset_ref.niantic_spz_v3_spz") /* Niantic SPZ v3 (.spz) */,
                        AssetFormat::Spz,
                        None,
                        "spz",
                        "Niantic SPZ (.spz)",
                    ),
                    (
                        t("inspector.splat_asset_ref.playcanvas_compressed_ply_compressed_ply") /* PlayCanvas Compressed PLY (.compressed.ply) */,
                        AssetFormat::CompressedPly,
                        None,
                        "compressed.ply",
                        "Compressed PLY (.compressed.ply)",
                    ),
                    (
                        t("inspector.splat_asset_ref.standard_3dgs_ply_ply") /* Standard 3DGS PLY (.ply) */,
                        AssetFormat::Ply,
                        None,
                        "ply",
                        "3DGS PLY (.ply)",
                    ),
                    (
                        t("inspector.splat_asset_ref.antimatter15_splat_splat") /* Antimatter15 Splat (.splat) */,
                        AssetFormat::DotSplat,
                        None,
                        "splat",
                        "Splat (.splat)",
                    ),
                    (
                        t("inspector.splat_asset_ref.wavefront_obj_obj") /* Wavefront OBJ (.obj) */,
                        AssetFormat::Obj,
                        None,
                        "obj",
                        "Wavefront OBJ (.obj)",
                    ),
                    (
                        t("inspector.splat_asset_ref.stl_triangle_mesh_stl") /* STL Triangle Mesh (.stl) */,
                        AssetFormat::Stl,
                        None,
                        "stl",
                        "Binary STL (.stl)",
                    ),
                    (
                        t("inspector.splat_asset_ref.magicavoxel_vox_vox") /* MagicaVoxel VOX (.vox) */,
                        AssetFormat::Vox,
                        None,
                        "vox",
                        "MagicaVoxel (.vox)",
                    ),
                    (
                        t("inspector.splat_asset_ref.gltf_json_gltf") /* glTF JSON (.gltf) */,
                        AssetFormat::Gltf,
                        None,
                        "gltf",
                        "glTF JSON (.gltf)",
                    ),
                    (
                        t("inspector.splat_asset_ref.splax_ink_raw_bin") /* SplaX / Ink Raw (.bin) */,
                        AssetFormat::InkRaw,
                        None,
                        "bin",
                        "Raw 64B (.bin)",
                    ),
                ];
                for &(label, fmt, gmode, ext, filter_label) in choices {
                    if ui.button(label).clicked() {
                        ui.close_menu();
                        let primary_ext = ext.rsplit('.').next().unwrap_or(ext);
                        if let Some(p) = rfd::FileDialog::new()
                            .set_file_name(format!("{}.{ext}", bp.name))
                            .add_filter(filter_label, &[primary_ext])
                            .save_file()
                        {
                            ui_state.pending_export_asset = Some((p, Some(id), Some(fmt), gmode));
                        }
                    }
                }
            });
        });

        ui.separator();
        ui.horizontal(|ui| {
            let mut has_res = sa.import_res.is_some();
            if ui
                .checkbox(&mut has_res, t("inspector.splat_asset_ref.import_res") /* Import Res */)
                .on_hover_text(t("inspector.splat_asset_ref.override_sampling_spacing_triangle_meshes") /* Override sampling spacing for triangle meshes (.glb/.obj) and .vox models */)
                .changed()
            {
                sa.import_res = if has_res { Some(0.08) } else { None };
                sa.asset = engine_render_config::render_settings::AssetId::INVALID;
                changed = true;
                discrete = true;
            }
            if let Some(ref mut r) = sa.import_res {
                if ui
                    .add(
                        egui::DragValue::new(r)
                            .speed(0.005)
                            .range(0.01..=2.0)
                            .fixed_decimals(3),
                    )
                    .changed()
                {
                    sa.asset = engine_render_config::render_settings::AssetId::INVALID;
                    changed = true;
                }
            }
        });
        ui.horizontal(|ui| {
            let mut has_cap = sa.max_splats.is_some();
            if ui
                .checkbox(&mut has_cap, t("inspector.splat_asset_ref.max_splats") /* Max Splats */)
                .on_hover_text(t("inspector.splat_asset_ref.limit_maximum_splats_generated_when") /* Limit maximum splats generated when sampling dense triangle meshes */)
                .changed()
            {
                sa.max_splats = if has_cap { Some(50_000) } else { None };
                sa.asset = engine_render_config::render_settings::AssetId::INVALID;
                changed = true;
                discrete = true;
            }
            if let Some(ref mut cap) = sa.max_splats {
                if ui
                    .add(egui::DragValue::new(cap).speed(500.0).range(256..=500_000))
                    .changed()
                {
                    sa.asset = engine_render_config::render_settings::AssetId::INVALID;
                    changed = true;
                }
            }
        });
        if ui
            .checkbox(
                &mut sa.stylize_pixel,
                t("inspector.splat_asset_ref.stylize_pixel_harddisc") /* Stylize Pixel (HardDisc) */,
            )
            .on_hover_text(t("inspector.splat_asset_ref.apply_ink_splax_crisp_pixel") /* Apply Ink/SplaX crisp pixel-art disc footprints when importing triangle meshes */)
            .changed()
        {
            sa.asset = engine_render_config::render_settings::AssetId::INVALID;
            mat_footprint_override = Some(if sa.stylize_pixel {
                FootprintShape::HardDisc
            } else {
                FootprintShape::SoftGaussian
            });
            changed = true;
            discrete = true;
        }
        let mut aniso = sa.anisotropic_fit.unwrap_or(true);
        if ui
            .checkbox(
                &mut aniso,
                t("inspector.splat_asset_ref.anisotropic_ellipse_fit") /* Anisotropic Ellipse Fit */,
            )
            .on_hover_text(t("inspector.splat_asset_ref.align_gaussian_covariance_along_triangle") /* Align Gaussian covariance along triangle longest edges for crisper silhouettes */)
            .changed()
        {
            sa.anisotropic_fit = Some(aniso);
            sa.asset = engine_render_config::render_settings::AssetId::INVALID;
            changed = true;
            discrete = true;
        }
        ui.horizontal(|ui| {
            ui.label(t("inspector.splat_asset_ref.unit_scale") /* Unit Scale */);
            let mut us = sa.unit_scale.unwrap_or(1.0);
            if ui
                .add(egui::DragValue::new(&mut us).speed(0.01).range(0.001..=100.0).fixed_decimals(3))
                .changed()
            {
                sa.unit_scale = if (us - 1.0).abs() > 1e-4 { Some(us) } else { None };
                sa.asset = engine_render_config::render_settings::AssetId::INVALID;
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.splat_asset_ref.pivot") /* Pivot */);
            let cur_piv = sa
                .pivot_mode
                .as_deref()
                .unwrap_or("keep_origin")
                .to_string();
            for (key, lbl) in [
                ("keep_origin", t("inspector.splat_asset_ref.origin") /* Origin */),
                ("center", t("inspector.splat_asset_ref.center") /* Center */),
                ("bottom_center", t("inspector.splat_asset_ref.bottom") /* Bottom */),
            ] {
                if ui.selectable_label(cur_piv == key, lbl).clicked() {
                    sa.pivot_mode = if key == "keep_origin" { None } else { Some(key.to_string()) };
                    sa.asset = engine_render_config::render_settings::AssetId::INVALID;
                    changed = true;
                    discrete = true;
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.splat_asset_ref.up_axis") /* Up Axis */);
            let cur_up = sa.up_axis.as_deref().unwrap_or("auto").to_string();
            for (key, lbl) in [
                ("auto", t("common.auto") /* Auto */),
                ("y_up", t("inspector.splat_asset_ref.y_up") /* Y-Up */),
                ("z_up", t("inspector.splat_asset_ref.z_up") /* Z-Up */),
            ] {
                if ui.selectable_label(cur_up == key, lbl).clicked() {
                    sa.up_axis = if key == "auto" { None } else { Some(key.to_string()) };
                    sa.asset = engine_render_config::render_settings::AssetId::INVALID;
                    changed = true;
                    discrete = true;
                }
            }
        });

        if changed {
            let mut patch = EntityPatch::default().with_set("splat_asset", &sa);
            if let Some(fp) = mat_footprint_override {
                if let Some(mut m) = bp.get_comp::<PixelMaterialComp>("material") {
                    m.footprint = fp;
                    patch.set_comp("material", &m);
                }
            }
            ComponentEditOut {
                patch: Some(patch),
                coalesce_key: if discrete {
                    None
                } else {
                    Some(format!("sa:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 3. CSG Group ───────────────────────────

struct CsgGroupInspector;

impl ComponentInspector for CsgGroupInspector {
    fn type_id(&self) -> &'static str {
        "csg_group"
    }
    fn title(&self) -> &'static str {
        "CSG Sculpt Group"
    }
    fn icon(&self) -> &'static str {
        "🧩"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("csg_group")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("csg_group", &(CsgGroupComp { resolution: None }))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("csg_group")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut cg) = bp.get_comp::<CsgGroupComp>("csg_group") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.small(t("inspector.csg_group.child_proceduralsdf_nodes_jointly_csg") /* Child ProceduralSdf nodes are jointly CSG-evaluated and cached as one group asset. */);
        let mut has_res = cg.resolution.is_some();
        if ui
            .checkbox(&mut has_res, t("inspector.csg_group.custom_resolution_override") /* Custom Resolution Override */)
            .changed()
        {
            cg.resolution = if has_res { Some(0.11) } else { None };
            changed = true;
        }
        if let Some(ref mut r) = cg.resolution {
            changed |= ui
                .add(egui::Slider::new(r, 0.05..=0.28).text(t("inspector.csg_group.group_res") /* Group Res */))
                .changed();
        }
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("csg_group", &(cg))),
                coalesce_key: Some(format!("csg_group:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 4. Procedural SDF (Pure Geometry) ───────────────────────────

struct ProceduralSdfInspector;

impl ComponentInspector for ProceduralSdfInspector {
    fn type_id(&self) -> &'static str {
        "procedural_sdf"
    }
    fn title(&self) -> &'static str {
        "Procedural SDF"
    }
    fn icon(&self) -> &'static str {
        "◆"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("sdf")
    }
    fn add_default(&self, bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        let mut patch = EntityPatch::default().with_set("sdf", &(ProceduralSdfComp::default()));
        if !bp.has_comp("material") {
            patch.set_comp(
                "material",
                &PixelMaterialComp {
                    outline_group_id: next_kind_id,
                    ..Default::default()
                },
            );
        }
        patch
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("sdf")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut s) = bp.get_comp::<ProceduralSdfComp>("sdf") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let mut discrete = false;

        let cur_shape_name = sdf_shape_label(&s.shape);
        let cur_ext = s.shape.local_half_extents();
        let approx_r = cur_ext.x.max(cur_ext.y).max(cur_ext.z).max(0.1);
        let shape_choices: &[(&str, &str)] = &[
            ("Sphere", t("common.sphere") /* Sphere */),
            ("Box", t("inspector.procedural_sdf.box") /* Box */),
            ("RoundBox", t("inspector.procedural_sdf.roundbox") /* RoundBox */),
            ("Cylinder", t("common.cylinder") /* Cylinder */),
            ("Capsule", t("inspector.procedural_sdf.capsule") /* Capsule */),
            ("Torus", t("inspector.procedural_sdf.torus") /* Torus */),
            ("Cone", t("inspector.procedural_sdf.cone") /* Cone */),
            ("Ellipsoid", t("inspector.procedural_sdf.ellipsoid") /* Ellipsoid */),
            ("RoundedCone", t("inspector.procedural_sdf.roundedcone") /* RoundedCone */),
            ("HexPrism", t("inspector.procedural_sdf.hexprism") /* HexPrism */),
            ("Pyramid", t("inspector.procedural_sdf.pyramid") /* Pyramid */),
            ("Link", t("inspector.procedural_sdf.link") /* Link */),
            ("SplineTube", t("inspector.procedural_sdf.splinetube") /* SplineTube */),
            ("LatheProfile", t("inspector.procedural_sdf.latheprofile") /* LatheProfile */),
            ("ExtrudePolygon", t("inspector.procedural_sdf.extrudepolygon") /* ExtrudePolygon */),
            ("SplineSweep", t("inspector.procedural_sdf.splinesweep") /* SplineSweep */),
            ("TextExtrude", t("inspector.procedural_sdf.textextrude") /* TextExtrude */),
        ];
        let cur_shape_disp = shape_choices
            .iter()
            .find(|(k, _)| *k == cur_shape_name)
            .map(|(_, d)| *d)
            .unwrap_or(cur_shape_name);
        egui::ComboBox::from_id_salt(("sdf_shape", id.0))
            .selected_text(cur_shape_disp)
            .show_ui(ui, |ui| {
                for &(name, disp) in shape_choices {
                    if ui
                        .selectable_label(cur_shape_name == name, disp)
                        .clicked()
                        && cur_shape_name != name
                    {
                        s.shape = match name {
                            "Sphere" => SdfShape::Sphere { radius: approx_r },
                            "Box" => SdfShape::Box {
                                half_extents: cur_ext.to_array(),
                            },
                            "RoundBox" => SdfShape::RoundBox {
                                half_extents: cur_ext.to_array(),
                                radius: (approx_r * 0.12).clamp(0.01, 0.25),
                            },
                            "Cylinder" => SdfShape::Cylinder {
                                radius: cur_ext.x.max(0.1),
                                half_height: cur_ext.y.max(0.1),
                            },
                            "Capsule" => SdfShape::Capsule {
                                radius: (approx_r * 0.45).max(0.08),
                                half_height: (approx_r * 0.55).max(0.08),
                            },
                            "Torus" => SdfShape::Torus {
                                major_radius: approx_r * 0.75,
                                minor_radius: (approx_r * 0.25).max(0.05),
                            },
                            "Cone" => SdfShape::Cone {
                                radius: cur_ext.x.max(0.1),
                                height: (cur_ext.y * 2.0).max(0.2),
                            },
                            "Ellipsoid" => SdfShape::Ellipsoid {
                                radii: cur_ext.to_array(),
                            },
                            "RoundedCone" => SdfShape::RoundedCone {
                                r1: cur_ext.x.max(0.18),
                                r2: (cur_ext.x * 0.45).max(0.08),
                                height: (cur_ext.y * 2.0).max(0.6),
                            },
                            "HexPrism" => SdfShape::HexPrism {
                                radius: cur_ext.x.max(0.25),
                                half_height: cur_ext.y.max(0.45),
                            },
                            "Pyramid" => SdfShape::Pyramid {
                                half_width: cur_ext.x.max(0.35),
                                height: (cur_ext.y * 2.0).max(0.7),
                            },
                            "Link" => SdfShape::Link {
                                length: (approx_r * 0.45).max(0.18),
                                r1: (approx_r * 0.45).max(0.22),
                                r2: (approx_r * 0.16).max(0.08),
                            },
                            "SplineTube" => SdfShape::SplineTube {
                                points: vec![
                                    [-0.65, 0.0, 0.0],
                                    [-0.35, 0.65, 0.12],
                                    [0.35, 0.65, -0.12],
                                    [0.65, 0.0, 0.0],
                                ],
                                radii: vec![0.14, 0.11, 0.11, 0.14],
                                closed: false,
                            },
                            "LatheProfile" => SdfShape::LatheProfile {
                                points: vec![
                                    [0.36, -0.55],
                                    [0.10, -0.42],
                                    [0.10, -0.05],
                                    [0.42, 0.25],
                                    [0.46, 0.58],
                                    [0.34, 0.58],
                                ],
                            },
                            "SplineSweep" => SdfShape::SplineSweep {
                                spline: engine_curve::Spline3D::from_points(
                                    engine_curve::CurveKind::CatmullRom,
                                    false,
                                    [[-0.8, 0.0, 0.0], [0.0, 0.5, 0.25], [0.8, 0.0, 0.0]],
                                ),
                                profile: engine_curve::SweepProfile::Circle,
                                cap_ends: true,
                            },
                            "TextExtrude" => SdfShape::TextExtrude {
                                text: "SPLAX".to_string(),
                                font_path: None,
                                size: 0.8,
                                depth: 0.22,
                                bevel: 0.025,
                                letter_spacing: 0.0,
                                align: engine_splat::text_sdf::TextAlign::Center,
                            },
                            _ => SdfShape::ExtrudePolygon {
                                points: vec![
                                    [0.0, 0.55],
                                    [0.16, 0.18],
                                    [0.54, 0.18],
                                    [0.24, -0.06],
                                    [0.36, -0.48],
                                    [0.0, -0.22],
                                    [-0.36, -0.48],
                                    [-0.24, -0.06],
                                    [-0.54, 0.18],
                                    [-0.16, 0.18],
                                ],
                                half_depth: 0.16,
                                bevel: 0.03,
                            },
                        };
                        changed = true;
                        discrete = true;
                    }
                }
            });

        match &mut s.shape {
            SdfShape::Sphere { radius } => {
                changed |= ui
                    .add(egui::Slider::new(radius, 0.05..=4.0).text(t("common.radius") /* Radius */))
                    .changed();
            }
            SdfShape::Box { half_extents } => {
                ui.horizontal(|ui| {
                    ui.label(t("inspector.procedural_sdf.half_ext") /* Half Ext */);
                    changed |= drag_vec3_clamped(ui, half_extents, 0.02, 0.03..=6.0);
                });
            }
            SdfShape::RoundBox {
                half_extents,
                radius,
            } => {
                ui.horizontal(|ui| {
                    ui.label(t("inspector.procedural_sdf.half_ext") /* Half Ext */);
                    changed |= drag_vec3_clamped(ui, half_extents, 0.02, 0.03..=6.0);
                });
                changed |= ui
                    .add(egui::Slider::new(radius, 0.0..=1.0).text(t("inspector.procedural_sdf.bevel_r") /* Bevel R */))
                    .changed();
            }
            SdfShape::Cylinder {
                radius,
                half_height,
            }
            | SdfShape::Capsule {
                radius,
                half_height,
            }
            | SdfShape::HexPrism {
                radius,
                half_height,
            } => {
                changed |= ui
                    .add(egui::Slider::new(radius, 0.04..=4.0).text(t("common.radius") /* Radius */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(half_height, 0.04..=4.0).text(t("inspector.procedural_sdf.half_h") /* Half H */))
                    .changed();
            }
            SdfShape::Torus {
                major_radius,
                minor_radius,
            } => {
                changed |= ui
                    .add(egui::Slider::new(major_radius, 0.1..=4.0).text(t("inspector.procedural_sdf.major_r") /* Major R */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(minor_radius, 0.03..=1.5).text(t("inspector.procedural_sdf.minor_r") /* Minor R */))
                    .changed();
            }
            SdfShape::Cone { radius, height } => {
                changed |= ui
                    .add(egui::Slider::new(radius, 0.05..=4.0).text(t("common.radius") /* Radius */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(height, 0.08..=6.0).text(t("common.height") /* Height */))
                    .changed();
            }
            SdfShape::Ellipsoid { radii } => {
                ui.horizontal(|ui| {
                    ui.label(t("inspector.procedural_sdf.radii") /* Radii */);
                    changed |= drag_vec3_clamped(ui, radii, 0.02, 0.04..=5.0);
                });
            }
            SdfShape::RoundedCone { r1, r2, height } => {
                changed |= ui
                    .add(egui::Slider::new(r1, 0.03..=3.0).text(t("inspector.procedural_sdf.bottom_r1") /* Bottom R1 */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(r2, 0.03..=3.0).text(t("inspector.procedural_sdf.top_r2") /* Top R2 */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(height, 0.08..=6.0).text(t("common.height") /* Height */))
                    .changed();
            }
            SdfShape::Pyramid { half_width, height } => {
                changed |= ui
                    .add(egui::Slider::new(half_width, 0.05..=4.0).text(t("inspector.procedural_sdf.half_width") /* Half Width */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(height, 0.08..=6.0).text(t("common.height") /* Height */))
                    .changed();
            }
            SdfShape::Link { length, r1, r2 } => {
                changed |= ui
                    .add(egui::Slider::new(length, 0.0..=3.0).text(t("inspector.procedural_sdf.link_len") /* Link Len */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(r1, 0.06..=3.0).text(t("inspector.procedural_sdf.major_r1") /* Major R1 */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(r2, 0.02..=1.2).text(t("inspector.procedural_sdf.tube_r2") /* Tube R2 */))
                    .changed();
            }
            SdfShape::SplineTube {
                points,
                radii,
                closed,
            } => {
                if ui.checkbox(closed, t("inspector.procedural_sdf.closed_loop") /* Closed Loop */).changed() {
                    changed = true;
                    discrete = true;
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button(t("inspector.procedural_sdf.arch") /* Arch */).clicked() {
                        *points = vec![
                            [-0.65, 0.0, 0.0],
                            [-0.35, 0.65, 0.12],
                            [0.35, 0.65, -0.12],
                            [0.65, 0.0, 0.0],
                        ];
                        *radii = vec![0.14, 0.11, 0.11, 0.14];
                        *closed = false;
                        changed = true;
                        discrete = true;
                    }
                    if ui.small_button(t("inspector.procedural_sdf.ring") /* Ring */).clicked() {
                        *points = vec![
                            [0.5, 0.0, 0.0],
                            [0.0, 0.0, 0.5],
                            [-0.5, 0.0, 0.0],
                            [0.0, 0.0, -0.5],
                        ];
                        *radii = vec![0.12, 0.12, 0.12, 0.12];
                        *closed = true;
                        changed = true;
                        discrete = true;
                    }
                    if ui.small_button(t("inspector.procedural_sdf.point") /* + Point */).clicked() && points.len() < 32 {
                        let last = points.last().copied().unwrap_or([0.0; 3]);
                        points.push([last[0] + 0.3, last[1] + 0.2, last[2]]);
                        radii.push(radii.last().copied().unwrap_or(0.12));
                        changed = true;
                        discrete = true;
                    }
                });
                let mut remove_idx = None;
                egui::CollapsingHeader::new(tf("inspector.procedural_sdf.control_points_points_count", &[("points_count", &points.len())]) /* Control Points ({points_count}) */)
                    .id_salt(("spline_pts", id.0))
                    .default_open(false)
                    .show(ui, |ui| {
                        while radii.len() < points.len() {
                            radii.push(0.12);
                        }
                        for i in 0..points.len() {
                            ui.horizontal(|ui| {
                                ui.small(format!("{i}:"));
                                changed |= drag_vec3_clamped(ui, &mut points[i], 0.02, -5.0..=5.0);
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut radii[i])
                                            .speed(0.01)
                                            .range(0.02..=1.5)
                                            .prefix("r:"),
                                    )
                                    .changed();
                                if points.len() > 2 && ui.small_button("✖").clicked() {
                                    remove_idx = Some(i);
                                }
                            });
                        }
                    });
                if let Some(i) = remove_idx {
                    points.remove(i);
                    if i < radii.len() {
                        radii.remove(i);
                    }
                    changed = true;
                    discrete = true;
                }
            }
            SdfShape::LatheProfile { points } => {
                if crate::profile_canvas::draw_profile_canvas_2d(
                    ui,
                    ("lathe_canvas", id.0),
                    points,
                    crate::profile_canvas::ProfileCanvasMode::LatheHalfProfile,
                    1.2,
                ) {
                    changed = true;
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button(t("inspector.procedural_sdf.goblet") /* Goblet */).clicked() {
                        *points = vec![
                            [0.36, -0.55],
                            [0.10, -0.42],
                            [0.10, -0.05],
                            [0.42, 0.25],
                            [0.46, 0.58],
                            [0.34, 0.58],
                        ];
                        changed = true;
                        discrete = true;
                    }
                    if ui.small_button(t("inspector.procedural_sdf.vase") /* Vase */).clicked() {
                        *points = vec![
                            [0.24, -0.55],
                            [0.44, -0.10],
                            [0.22, 0.32],
                            [0.32, 0.55],
                        ];
                        changed = true;
                        discrete = true;
                    }
                    if ui.small_button(t("inspector.procedural_sdf.point_2") /* + Point */).clicked() && points.len() < 32 {
                        let last = points.last().copied().unwrap_or([0.25, 0.0]);
                        points.push([last[0], (last[1] + 0.2).clamp(-4.0, 4.0)]);
                        changed = true;
                        discrete = true;
                    }
                });
                let mut remove_idx = None;
                egui::CollapsingHeader::new(tf("inspector.procedural_sdf.profile_points_points_count", &[("points_count", &points.len())]) /* Profile Points ({points_count}) */)
                    .id_salt(("lathe_pts", id.0))
                    .default_open(false)
                    .show(ui, |ui| {
                        for i in 0..points.len() {
                            ui.horizontal(|ui| {
                                ui.small(format!("{i}:"));
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut points[i][0])
                                            .speed(0.01)
                                            .range(0.01..=4.0)
                                            .prefix("R:"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut points[i][1])
                                            .speed(0.01)
                                            .range(-4.0..=4.0)
                                            .prefix("Y:"),
                                    )
                                    .changed();
                                if points.len() > 2 && ui.small_button("✖").clicked() {
                                    remove_idx = Some(i);
                                }
                            });
                        }
                    });
                if let Some(i) = remove_idx {
                    points.remove(i);
                    changed = true;
                    discrete = true;
                }
            }
            SdfShape::ExtrudePolygon {
                points,
                half_depth,
                bevel,
            } => {
                changed |= ui
                    .add(egui::Slider::new(half_depth, 0.02..=2.5).text(t("inspector.procedural_sdf.half_depth") /* Half Depth */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(bevel, 0.0..=0.5).text(t("inspector.procedural_sdf.bevel") /* Bevel */))
                    .changed();
                if crate::profile_canvas::draw_profile_canvas_2d(
                    ui,
                    ("poly_canvas", id.0),
                    points,
                    crate::profile_canvas::ProfileCanvasMode::ClosedPolygon,
                    1.0,
                ) {
                    changed = true;
                }
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button(t("inspector.procedural_sdf.star") /* Star */).clicked() {
                        *points = vec![
                            [0.0, 0.55],
                            [0.16, 0.18],
                            [0.54, 0.18],
                            [0.24, -0.06],
                            [0.36, -0.48],
                            [0.0, -0.22],
                            [-0.36, -0.48],
                            [-0.24, -0.06],
                            [-0.54, 0.18],
                            [-0.16, 0.18],
                        ];
                        changed = true;
                        discrete = true;
                    }
                    if ui.small_button(t("inspector.procedural_sdf.shield") /* Shield */).clicked() {
                        *points = vec![
                            [-0.42, 0.50],
                            [0.42, 0.50],
                            [0.42, -0.05],
                            [0.0, -0.55],
                            [-0.42, -0.05],
                        ];
                        changed = true;
                        discrete = true;
                    }
                    if ui.small_button(t("inspector.procedural_sdf.vertex") /* + Vertex */).clicked() && points.len() < 32 {
                        let last = points.last().copied().unwrap_or([0.2, 0.2]);
                        points.push([last[0] * 0.8 + 0.1, last[1] * 0.8]);
                        changed = true;
                        discrete = true;
                    }
                });
                let mut remove_idx = None;
                egui::CollapsingHeader::new(tf("inspector.procedural_sdf.polygon_vertices_points_count", &[("points_count", &points.len())]) /* Polygon Vertices ({points_count}) */)
                    .id_salt(("poly_pts", id.0))
                    .default_open(false)
                    .show(ui, |ui| {
                        for i in 0..points.len() {
                            ui.horizontal(|ui| {
                                ui.small(format!("{i}:"));
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut points[i][0])
                                            .speed(0.01)
                                            .range(-4.0..=4.0)
                                            .prefix("X:"),
                                    )
                                    .changed();
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut points[i][1])
                                            .speed(0.01)
                                            .range(-4.0..=4.0)
                                            .prefix("Y:"),
                                    )
                                    .changed();
                                if points.len() > 3 && ui.small_button("✖").clicked() {
                                    remove_idx = Some(i);
                                }
                            });
                        }
                    });
                if let Some(i) = remove_idx {
                    points.remove(i);
                    changed = true;
                    discrete = true;
                }
            }
            SdfShape::SplineSweep {
                spline,
                cap_ends,
                ..
            } => {
                changed |= ui.checkbox(&mut spline.closed, t("inspector.procedural_sdf.closed_loop") /* Closed Loop */).changed();
                changed |= ui.checkbox(cap_ends, t("inspector.procedural_sdf.cap_ends") /* Cap Ends */).changed();
                ui.small(tf("inspector.procedural_sdf.splinesweep_points_count_control_points", &[("points_count", &spline.points.len()), ("kind", &format!("{:?}", spline.kind))]) /* SplineSweep: {points_count} control points ({kind}) */);
            }
            SdfShape::TextExtrude {
                text,
                font_path,
                size,
                depth,
                bevel,
                letter_spacing,
                align,
            } => {
                ui.horizontal(|ui| {
                    ui.label(t("inspector.procedural_sdf.text") /* Text: */);
                    if ui.text_edit_singleline(text).changed() {
                        changed = true;
                        discrete = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(t("inspector.procedural_sdf.font") /* Font: */);
                    let mut fp_str = font_path.clone().unwrap_or_default();
                    if ui.text_edit_singleline(&mut fp_str).changed() {
                        *font_path = if fp_str.trim().is_empty() {
                            None
                        } else {
                            Some(fp_str)
                        };
                        changed = true;
                        discrete = true;
                    }
                    if ui
                        .small_button("📂")
                        .on_hover_text(t("inspector.procedural_sdf.pick_ttf_otf_font") /* Pick .ttf/.otf font */)
                        .clicked()
                    {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter(t("inspector.procedural_sdf.font_2") /* Font */, &["ttf", "otf"])
                            .pick_file()
                        {
                            *font_path = Some(p.display().to_string());
                            changed = true;
                            discrete = true;
                        }
                    }
                });
                changed |= ui.add(egui::Slider::new(size, 0.1..=6.0).text(t("inspector.procedural_sdf.size") /* Size */)).changed();
                changed |= ui.add(egui::Slider::new(depth, 0.02..=2.0).text(t("inspector.procedural_sdf.depth") /* Depth */)).changed();
                changed |= ui.add(egui::Slider::new(bevel, 0.0..=0.2).text(t("inspector.procedural_sdf.bevel") /* Bevel */)).changed();
                changed |= ui
                    .add(egui::Slider::new(letter_spacing, -0.2..=0.8).text(t("inspector.procedural_sdf.spacing") /* Spacing */))
                    .changed();
                ui.horizontal(|ui| {
                    ui.label(t("inspector.procedural_sdf.align") /* Align: */);
                    for (a, lbl) in [
                        (engine_splat::text_sdf::TextAlign::Left, t("inspector.procedural_sdf.left") /* Left */),
                        (engine_splat::text_sdf::TextAlign::Center, t("inspector.procedural_sdf.center") /* Center */),
                        (engine_splat::text_sdf::TextAlign::Right, t("inspector.procedural_sdf.right") /* Right */),
                    ] {
                        if ui.selectable_label(*align == a, lbl).clicked() {
                            *align = a;
                            changed = true;
                            discrete = true;
                        }
                    }
                });
            }
        }

        ui.horizontal(|ui| {
            ui.label(t("inspector.procedural_sdf.csg") /* CSG: */);
            let op_name = csg_op_label(s.op);
            let op_choices: &[(&str, &str)] = &[
                ("Union", t("inspector.procedural_sdf.union") /* Union */),
                ("Subtract", t("inspector.procedural_sdf.subtract") /* Subtract */),
                ("Intersect", t("inspector.procedural_sdf.intersect") /* Intersect */),
                ("SmoothUnion", t("inspector.procedural_sdf.smoothunion") /* SmoothUnion */),
                ("SmoothSubtract", t("inspector.procedural_sdf.smoothsubtract") /* SmoothSubtract */),
                ("SmoothIntersect", t("inspector.procedural_sdf.smoothintersect") /* SmoothIntersect */),
            ];
            let op_disp = op_choices
                .iter()
                .find(|(k, _)| *k == op_name)
                .map(|(_, d)| *d)
                .unwrap_or(op_name);
            egui::ComboBox::from_id_salt(("csg_op", id.0))
                .selected_text(op_disp)
                .width(132.0)
                .show_ui(ui, |ui| {
                    for &(name, disp) in op_choices {
                        if ui.selectable_label(op_name == name, disp).clicked() && op_name != name {
                            s.op = match name {
                                "Union" => CsgOp::Union,
                                "Subtract" => CsgOp::Subtract,
                                "Intersect" => CsgOp::Intersect,
                                "SmoothUnion" => CsgOp::SmoothUnion { k: 0.18 },
                                "SmoothSubtract" => CsgOp::SmoothSubtract { k: 0.18 },
                                _ => CsgOp::SmoothIntersect { k: 0.18 },
                            };
                            changed = true;
                            discrete = true;
                        }
                    }
                });
            match &mut s.op {
                CsgOp::SmoothUnion { k }
                | CsgOp::SmoothSubtract { k }
                | CsgOp::SmoothIntersect { k } => {
                    changed |= ui
                        .add(egui::DragValue::new(k).speed(0.01).range(0.01..=2.0).prefix("k="))
                        .changed();
                }
                _ => {}
            }
        });

        // ── Composable SDF Modifiers Stack (9 operators) ──
        ui.separator();
        ui.horizontal(|ui| {
            ui.strong(tf("inspector.procedural_sdf.modifiers_modifiers_count_max_sdf", &[("modifiers_count", &s.modifiers.len()), ("max_sdf_modifiers", &MAX_SDF_MODIFIERS)]) /* Modifiers ({modifiers_count}/{max_sdf_modifiers}) */);
            if s.modifiers.len() < MAX_SDF_MODIFIERS {
                ui.menu_button(t("inspector.procedural_sdf.add") /* + Add ▾ */, |ui| {
                    let presets: &[(&str, SdfModifier)] = &[
                        (
                            t("inspector.procedural_sdf.mirror_symmetry") /* Mirror (Symmetry) */,
                            SdfModifier::Mirror {
                                axes: [true, false, false],
                                offset: [0.0; 3],
                            },
                        ),
                        (
                            t("inspector.procedural_sdf.twist") /* Twist */,
                            SdfModifier::Twist {
                                axis: SdfAxis::Y,
                                strength: 1.2,
                            },
                        ),
                        (
                            t("inspector.procedural_sdf.bend") /* Bend */,
                            SdfModifier::Bend {
                                axis: SdfAxis::Y,
                                curvature: 0.5,
                            },
                        ),
                        (
                            t("inspector.procedural_sdf.taper") /* Taper */,
                            SdfModifier::Taper {
                                axis: SdfAxis::Y,
                                factor: 0.35,
                            },
                        ),
                        (
                            t("inspector.procedural_sdf.onionshell_hollow") /* OnionShell (Hollow) */,
                            SdfModifier::OnionShell { thickness: 0.08 },
                        ),
                        (
                            t("inspector.procedural_sdf.round_fillet") /* Round (Fillet) */,
                            SdfModifier::Round { radius: 0.06 },
                        ),
                        (
                            t("inspector.procedural_sdf.repeatfinite_grid") /* RepeatFinite (Grid) */,
                            SdfModifier::RepeatFinite {
                                spacing: [0.9, 0.9, 0.9],
                                count: [2, 1, 1],
                            },
                        ),
                        (
                            t("inspector.procedural_sdf.radialarray_polar") /* RadialArray (Polar) */,
                            SdfModifier::RadialArray {
                                axis: SdfAxis::Y,
                                count: 6,
                                radius_offset: 0.35,
                            },
                        ),
                        (
                            t("inspector.procedural_sdf.displacenoise_organic") /* DisplaceNoise (Organic) */,
                            SdfModifier::DisplaceNoise {
                                amplitude: 0.06,
                                frequency: 3.5,
                                octaves: 3,
                                seed: 42,
                            },
                        ),
                        (
                            t("inspector.procedural_sdf.voxelsurface_ink_voxel") /* VoxelSurface (Ink Voxel) */,
                            SdfModifier::VoxelSurface {
                                style: engine_splat::sdf::VoxelSurfaceStyle::Cubes,
                                cell_size: 0.16,
                                bevel: 0.015,
                            },
                        ),
                        (
                            t("inspector.procedural_sdf.facetedsurface_low_poly") /* FacetedSurface (Low-Poly) */,
                            SdfModifier::FacetedSurface {
                                facet_size: 0.28,
                                angular_quant_deg: 30.0,
                                ridge_darken: 0.18,
                            },
                        ),
                    ];
                    for (label, preset) in presets {
                        if ui.button(*label).clicked() {
                            s.modifiers.push(preset.clone());
                            changed = true;
                            discrete = true;
                            ui.close_menu();
                        }
                    }
                });
            }
            if !s.modifiers.is_empty() && ui.small_button(t("inspector.procedural_sdf.clear") /* Clear */).clicked() {
                s.modifiers.clear();
                changed = true;
                discrete = true;
            }
        });

        let mut mod_swap_up: Option<usize> = None;
        let mut mod_remove: Option<usize> = None;
        for (mi, modifier) in s.modifiers.iter_mut().enumerate() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.strong(format!("{}. {}", mi + 1, sdf_modifier_label(modifier)));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("✖").clicked() {
                            mod_remove = Some(mi);
                        }
                        if mi > 0 && ui.small_button("▲").clicked() {
                            mod_swap_up = Some(mi);
                        }
                    });
                });
                match modifier {
                    SdfModifier::Mirror { axes, offset } => {
                        ui.horizontal(|ui| {
                            if ui.checkbox(&mut axes[0], "X").changed()
                                | ui.checkbox(&mut axes[1], "Y").changed()
                                | ui.checkbox(&mut axes[2], "Z").changed()
                            {
                                changed = true;
                                discrete = true;
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(t("inspector.procedural_sdf.offset") /* Offset */);
                            changed |= drag_vec3_clamped(ui, offset, 0.02, -4.0..=4.0);
                        });
                    }
                    SdfModifier::Twist { axis, strength } => {
                        if edit_sdf_axis(ui, ("twist_ax", id.0, mi), axis) {
                            changed = true;
                            discrete = true;
                        }
                        changed |= ui
                            .add(egui::Slider::new(strength, -8.0..=8.0).text(t("common.strength") /* Strength */))
                            .changed();
                    }
                    SdfModifier::Bend { axis, curvature } => {
                        if edit_sdf_axis(ui, ("bend_ax", id.0, mi), axis) {
                            changed = true;
                            discrete = true;
                        }
                        changed |= ui
                            .add(egui::Slider::new(curvature, -4.0..=4.0).text(t("inspector.procedural_sdf.curvature") /* Curvature */))
                            .changed();
                    }
                    SdfModifier::Taper { axis, factor } => {
                        if edit_sdf_axis(ui, ("taper_ax", id.0, mi), axis) {
                            changed = true;
                            discrete = true;
                        }
                        changed |= ui
                            .add(egui::Slider::new(factor, -2.5..=2.5).text(t("inspector.procedural_sdf.factor") /* Factor */))
                            .changed();
                    }
                    SdfModifier::OnionShell { thickness } => {
                        changed |= ui
                            .add(egui::Slider::new(thickness, 0.01..=1.0).text(t("inspector.procedural_sdf.thickness") /* Thickness */))
                            .changed();
                    }
                    SdfModifier::Round { radius } => {
                        changed |= ui
                            .add(egui::Slider::new(radius, 0.0..=0.8).text(t("inspector.procedural_sdf.radius") /* Radius */))
                            .changed();
                    }
                    SdfModifier::RepeatFinite { spacing, count } => {
                        ui.horizontal(|ui| {
                            ui.label(t("inspector.procedural_sdf.space") /* Space */);
                            changed |= drag_vec3_clamped(ui, spacing, 0.02, 0.05..=8.0);
                        });
                        ui.horizontal(|ui| {
                            ui.label(t("inspector.procedural_sdf.count") /* Count */);
                            for (ax, lbl) in [(0, "X:"), (1, "Y:"), (2, "Z:")] {
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(&mut count[ax])
                                            .range(1..=16)
                                            .prefix(lbl),
                                    )
                                    .changed();
                            }
                        });
                    }
                    SdfModifier::RadialArray {
                        axis,
                        count,
                        radius_offset,
                    } => {
                        if edit_sdf_axis(ui, ("rad_ax", id.0, mi), axis) {
                            changed = true;
                            discrete = true;
                        }
                        changed |= ui
                            .add(egui::Slider::new(count, 1..=32).text(t("inspector.procedural_sdf.count") /* Count */))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(radius_offset, -2.0..=4.0).text(t("inspector.procedural_sdf.radius_off") /* Radius Off */))
                            .changed();
                    }
                    SdfModifier::DisplaceNoise {
                        amplitude,
                        frequency,
                        octaves,
                        seed,
                    } => {
                        changed |= ui
                            .add(egui::Slider::new(amplitude, 0.0..=0.5).text(t("inspector.procedural_sdf.amplitude") /* Amplitude */))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(frequency, 0.2..=20.0).text(t("inspector.procedural_sdf.frequency") /* Frequency */))
                            .changed();
                        ui.horizontal(|ui| {
                            changed |= ui
                                .add(egui::Slider::new(octaves, 1..=5).text(t("inspector.procedural_sdf.octaves") /* Octaves */))
                                .changed();
                            changed |= ui
                                .add(egui::DragValue::new(seed).prefix(t("common.seed") /* Seed: */))
                                .changed();
                        });
                    }
                    SdfModifier::VoxelSurface {
                        style,
                        cell_size,
                        bevel,
                    } => {
                        ui.horizontal(|ui| {
                            ui.label(t("inspector.procedural_sdf.style") /* Style: */);
                            for (st, lbl) in [
                                (engine_splat::sdf::VoxelSurfaceStyle::Cubes, t("inspector.procedural_sdf.cubes") /* Cubes */),
                                (engine_splat::sdf::VoxelSurfaceStyle::Columns, t("inspector.procedural_sdf.columns") /* Columns */),
                                (engine_splat::sdf::VoxelSurfaceStyle::Slabs, t("inspector.procedural_sdf.slabs") /* Slabs */),
                                (engine_splat::sdf::VoxelSurfaceStyle::Relief, t("inspector.procedural_sdf.relief") /* Relief */),
                            ] {
                                if ui.selectable_label(*style == st, lbl).clicked() {
                                    *style = st;
                                    changed = true;
                                    discrete = true;
                                }
                            }
                        });
                        changed |= ui
                            .add(egui::Slider::new(cell_size, 0.04..=1.0).text(t("inspector.procedural_sdf.cell_size") /* Cell Size */))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(bevel, 0.0..=0.15).text(t("inspector.procedural_sdf.bevel") /* Bevel */))
                            .changed();
                    }
                    SdfModifier::FacetedSurface {
                        facet_size,
                        angular_quant_deg,
                        ridge_darken,
                    } => {
                        changed |= ui
                            .add(egui::Slider::new(facet_size, 0.06..=1.5).text(t("inspector.procedural_sdf.facet_size") /* Facet Size */))
                            .changed();
                        changed |= ui
                            .add(
                                egui::Slider::new(angular_quant_deg, 10.0..=60.0)
                                    .text(t("inspector.procedural_sdf.angle_quant") /* Angle Quant ° */),
                            )
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(ridge_darken, 0.0..=0.6).text(t("inspector.procedural_sdf.ridge_darken") /* Ridge Darken */))
                            .changed();
                    }
                }
            });
        }
        if let Some(i) = mod_swap_up {
            s.modifiers.swap(i - 1, i);
            changed = true;
            discrete = true;
        }
        if let Some(i) = mod_remove {
            s.modifiers.remove(i);
            changed = true;
            discrete = true;
        }

        ui.separator();
        changed |= ui
            .add(egui::Slider::new(&mut s.splat_scale, 0.3..=2.0).text(t("inspector.procedural_sdf.splat_scale") /* Splat Scale */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.anisotropy, 0.05..=1.0).text(t("inspector.procedural_sdf.anisotropy") /* Anisotropy */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut s.jitter, 0.0..=1.0).text(t("inspector.procedural_sdf.jitter") /* Jitter */))
            .changed();

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("sdf", &(s))),
                coalesce_key: if discrete {
                    None
                } else {
                    Some(format!("sdf:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 5. Particle Volume ───────────────────────────

struct ParticleVolumeInspector;

impl ComponentInspector for ParticleVolumeInspector {
    fn type_id(&self) -> &'static str {
        "particle_volume"
    }
    fn title(&self) -> &'static str {
        "Particle Volume"
    }
    fn icon(&self) -> &'static str {
        "✦"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("particle_volume")
    }
    fn add_default(&self, bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        let mut patch = EntityPatch::default().with_set("particle_volume", &(ParticleVolumeComp::default()));
        if !bp.has_comp("material") {
            patch.set_comp(
                "material",
                &PixelMaterialComp {
                    color: [44, 232, 245],
                    color_alt: Some([0, 153, 219]),
                    ramp_id: 3,
                    outline_group_id: next_kind_id,
                    ..Default::default()
                },
            );
        }
        patch
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("particle_volume")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut pv) = bp.get_comp::<ParticleVolumeComp>("particle_volume") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        ui.horizontal(|ui| {
            ui.label(t("inspector.particle_volume.half_ext") /* Half Ext */);
            changed |= drag_vec3_clamped(ui, &mut pv.half_extents, 0.02, 0.02..=6.0);
        });

        // Deferred particle count slider — commits & rebakes ONLY on drag release / focus loss!
        let count_draft = ui_state.emitter_count_draft.get_or_insert(pv.count);
        let count_resp = ui.add(
            egui::Slider::new(count_draft, 10..=4000)
                .text(t("inspector.particle_volume.count_release_to_rebake") /* Count (release to rebake) */),
        );
        if !count_resp.dragged() && !count_resp.has_focus() {
            if (count_resp.drag_stopped() || count_resp.lost_focus() || count_resp.clicked())
                && *count_draft != pv.count
            {
                pv.count = *count_draft;
                changed = true;
            } else if *count_draft != pv.count && !count_resp.changed() {
                *count_draft = pv.count;
            }
        }

        changed |= ui
            .add(egui::Slider::new(&mut pv.radius, 0.02..=0.5).text(t("inspector.particle_volume.radius") /* Radius */))
            .changed();
        ui.horizontal(|ui| {
            ui.label(t("inspector.particle_volume.seed") /* Seed: */);
            changed |= ui.add(egui::DragValue::new(&mut pv.seed)).changed();
        });

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("particle_volume", &(pv))),
                coalesce_key: Some(format!("pv:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 6. Cloth Sheet ───────────────────────────

struct ClothSheetInspector;

impl ComponentInspector for ClothSheetInspector {
    fn type_id(&self) -> &'static str {
        "cloth_sheet"
    }
    fn title(&self) -> &'static str {
        "Cloth Sheet"
    }
    fn icon(&self) -> &'static str {
        "⚑"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("cloth")
    }
    fn add_default(&self, bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        let mut patch = EntityPatch::default().with_set("cloth", &(ClothSheetComp::default()));
        if !bp.has_comp("material") {
            patch.set_comp(
                "material",
                &PixelMaterialComp {
                    color: [228, 59, 68],
                    ramp_id: 7,
                    footprint: FootprintShape::Square,
                    outline_group_id: next_kind_id,
                    ..Default::default()
                },
            );
        }
        patch
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("cloth")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut c) = bp.get_comp::<ClothSheetComp>("cloth") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        let cols_draft = ui_state.cloth_cols_draft.get_or_insert(c.cols);
        let cols_resp = ui.add(
            egui::Slider::new(cols_draft, 3..=36)
                .text(t("inspector.cloth_sheet.cols_release") /* Cols (release) */),
        );
        if !cols_resp.dragged() && !cols_resp.has_focus() {
            if (cols_resp.drag_stopped() || cols_resp.lost_focus() || cols_resp.clicked())
                && *cols_draft != c.cols
            {
                c.cols = *cols_draft;
                changed = true;
            } else if *cols_draft != c.cols && !cols_resp.changed() {
                *cols_draft = c.cols;
            }
        }

        let rows_draft = ui_state.cloth_rows_draft.get_or_insert(c.rows);
        let rows_resp = ui.add(
            egui::Slider::new(rows_draft, 3..=36)
                .text(t("inspector.cloth_sheet.rows_release") /* Rows (release) */),
        );
        if !rows_resp.dragged() && !rows_resp.has_focus() {
            if (rows_resp.drag_stopped() || rows_resp.lost_focus() || rows_resp.clicked())
                && *rows_draft != c.rows
            {
                c.rows = *rows_draft;
                changed = true;
            } else if *rows_draft != c.rows && !rows_resp.changed() {
                *rows_draft = c.rows;
            }
        }

        changed |= ui
            .add(egui::Slider::new(&mut c.spacing, 0.04..=0.35).text(t("inspector.cloth_sheet.spacing") /* Spacing */))
            .changed();

        let pin_label = |pm: ClothPinMode| -> &'static str {
            match pm {
                ClothPinMode::None => t("inspector.cloth_sheet.none") /* None */,
                ClothPinMode::TopEdge => t("inspector.cloth_sheet.topedge") /* TopEdge */,
                ClothPinMode::TopCorners => t("inspector.cloth_sheet.topcorners") /* TopCorners */,
                ClothPinMode::LeftEdge => t("inspector.cloth_sheet.leftedge") /* LeftEdge */,
            }
        };
        egui::ComboBox::from_id_salt(("cloth_pin", id.0))
            .selected_text(pin_label(c.pin_mode))
            .show_ui(ui, |ui| {
                for pm in [
                    ClothPinMode::None,
                    ClothPinMode::TopEdge,
                    ClothPinMode::TopCorners,
                    ClothPinMode::LeftEdge,
                ] {
                    changed |= ui
                        .selectable_value(&mut c.pin_mode, pm, pin_label(pm))
                        .changed();
                }
            });

        changed |= ui
            .add(
                egui::Slider::new(&mut c.stretch_stiffness, 0.1..=1.0)
                    .text(t("inspector.cloth_sheet.stretch") /* Stretch */),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut c.bend_stiffness, 0.0..=0.8)
                    .text(t("inspector.cloth_sheet.bend") /* Bend */),
            )
            .changed();
        changed |= ui
            .add(
                egui::Slider::new(&mut c.tear_stretch_ratio, 0.0..=5.0)
                    .text(t("inspector.cloth_sheet.tear_ratio") /* Tear Ratio */),
            )
            .changed();

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("cloth", &(c))),
                coalesce_key: Some(format!("cloth:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 7. Pixel Material (Shared Across All Renderables!) ───────────────────────────

struct PixelMaterialInspector;

impl ComponentInspector for PixelMaterialInspector {
    fn type_id(&self) -> &'static str {
        "pixel_material"
    }
    fn title(&self) -> &'static str {
        "PBR / Pixel Material"
    }
    fn icon(&self) -> &'static str {
        "🎨"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("material")
    }
    fn add_default(&self, _bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("material", &(PixelMaterialComp {
                outline_group_id: next_kind_id,
                ..Default::default()
            }))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("material")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut m) = bp.get_comp::<PixelMaterialComp>("material") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        // ─── Group 1: UE 5.9 Surface PBR ───────────────────────────
        ui.strong(t("inspector.pixel_material.surface_pbr_zero_rebake_live") /* Surface PBR (Zero-Rebake Live) */);
        ui.horizontal(|ui| {
            ui.label(t("inspector.pixel_material.base_color") /* Base Color: */);
            changed |= ui.color_edit_button_srgb(&mut m.color).changed();
            let mut has_alt = m.color_alt.is_some();
            if ui.checkbox(&mut has_alt, t("inspector.pixel_material.alt") /* Alt */).changed() {
                m.color_alt = if has_alt { Some(m.color) } else { None };
                changed = true;
            }
            if let Some(ref mut alt) = m.color_alt {
                changed |= ui.color_edit_button_srgb(alt).changed();
            }
        });
        changed |= ui
            .add(egui::Slider::new(&mut m.metallic, 0.0..=1.0).text(t("common.metallic") /* Metallic */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut m.roughness, 0.04..=1.0).text(t("common.roughness") /* Roughness */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut m.specular, 0.0..=1.0).text(t("inspector.pixel_material.specular") /* Specular */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut m.ao, 0.0..=1.0).text(t("inspector.pixel_material.material_ao") /* Material AO */))
            .changed();
        ui.horizontal(|ui| {
            ui.label(t("inspector.pixel_material.emissive") /* Emissive: */);
            let mut em_rgb = [
                (m.emissive_color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (m.emissive_color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (m.emissive_color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            ];
            if ui.color_edit_button_srgb(&mut em_rgb).changed() {
                m.emissive_color = [
                    em_rgb[0] as f32 / 255.0,
                    em_rgb[1] as f32 / 255.0,
                    em_rgb[2] as f32 / 255.0,
                ];
                changed = true;
            }
            changed |= ui
                .add(
                    egui::DragValue::new(&mut m.emissive_intensity)
                        .speed(0.1)
                        .range(0.0..=50.0)
                        .prefix(t("inspector.pixel_material.int") /* Int: */),
                )
                .changed();
        });

        // ─── Group 2: UE 5.9 Shading Model ─────────────────────────
        ui.separator();
        ui.strong(t("inspector.pixel_material.shading_model") /* Shading Model */);
        let sm_label = |sm: ShadingModel| -> &'static str {
            match sm {
                ShadingModel::Unlit => t("common.unlit") /* Unlit */,
                ShadingModel::DefaultLit => t("inspector.pixel_material.default_lit") /* Default Lit */,
                ShadingModel::Subsurface => t("inspector.pixel_material.subsurface") /* Subsurface */,
                ShadingModel::TwoSidedFoliage => {
                    t("inspector.pixel_material.two_sided_foliage") /* Two-Sided Foliage */
                }
                ShadingModel::ClearCoat => t("inspector.pixel_material.clear_coat") /* Clear Coat */,
                ShadingModel::Cloth => t("inspector.pixel_material.cloth_fuzz") /* Cloth (Fuzz) */,
                ShadingModel::VolumetricMedia => {
                    t("inspector.pixel_material.volumetric_media_3dgs") /* Volumetric Media (3DGS) */
                }
            }
        };
        egui::ComboBox::from_id_salt(("mat_sm", id.0))
            .selected_text(sm_label(m.shading_model))
            .show_ui(ui, |ui| {
                for sm in ShadingModel::ALL {
                    changed |= ui
                        .selectable_value(&mut m.shading_model, sm, sm_label(sm))
                        .changed();
                }
            });
        match m.shading_model {
            ShadingModel::ClearCoat => {
                changed |= ui
                    .add(egui::Slider::new(&mut m.clear_coat, 0.0..=1.0).text(t("inspector.pixel_material.clear_coat_2") /* Clear Coat */))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut m.clear_coat_roughness, 0.02..=1.0)
                            .text(t("inspector.pixel_material.coat_rough") /* Coat Rough */),
                    )
                    .changed();
            }
            ShadingModel::Subsurface
            | ShadingModel::TwoSidedFoliage
            | ShadingModel::Cloth => {
                let lbl = if m.shading_model == ShadingModel::Cloth {
                    t("inspector.pixel_material.fuzz_color") /* Fuzz Color: */
                } else {
                    t("inspector.pixel_material.subsurface_2") /* Subsurface: */
                };
                ui.horizontal(|ui| {
                    ui.label(lbl);
                    changed |= ui.color_edit_button_srgb(&mut m.subsurface_color).changed();
                });
                let op_lbl = if m.shading_model == ShadingModel::Cloth {
                    t("inspector.pixel_material.cloth_weight") /* Cloth Weight */
                } else {
                    t("inspector.pixel_material.sss_opacity") /* SSS Opacity */
                };
                changed |= ui
                    .add(egui::Slider::new(&mut m.subsurface_opacity, 0.0..=1.0).text(op_lbl))
                    .changed();
            }
            ShadingModel::VolumetricMedia => {
                ui.separator();
                ui.strong(t("inspector.pixel_material.volumetric_gaussian_media") /* Volumetric Gaussian Media */);
                changed |= ui
                    .add(egui::Slider::new(&mut m.vol_density, 0.05..=12.0).text(t("inspector.pixel_material.density_t") /* Density σt */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut m.vol_absorption, 0.0..=4.0).text(t("inspector.pixel_material.absorption") /* Absorption */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut m.vol_phase_g_fwd, -0.5..=0.95).text(t("inspector.pixel_material.hg_fwd_g") /* HG Fwd g */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut m.vol_phase_g_back, -0.8..=0.4).text(t("inspector.pixel_material.hg_back_g") /* HG Back g */))
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut m.vol_phase_lobe_blend, 0.0..=1.0)
                            .text(t("inspector.pixel_material.lobe_blend") /* Lobe Blend */),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut m.vol_multi_scatter, 0.0..=2.0)
                            .text(t("inspector.pixel_material.multi_scatter") /* Multi-Scatter */),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut m.vol_blackbody_temp_k, 0.0..=6500.0)
                            .text(t("inspector.pixel_material.blackbody_k") /* Blackbody K */),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut m.vol_blackbody_intensity, 0.0..=8.0)
                            .text(t("inspector.pixel_material.blackbody_int") /* Blackbody Int */),
                    )
                    .changed();
                ui.horizontal(|ui| {
                    changed |= ui.checkbox(&mut m.vol_cast_shadow, t("inspector.pixel_material.cast_mboit") /* Cast MBOIT */).changed();
                    changed |= ui.checkbox(&mut m.vol_receive_shadows, t("inspector.pixel_material.recv_shadows") /* Recv Shadows */).changed();
                });
                egui::ComboBox::from_id_salt(("mat_vol_stylize", id.0))
                    .selected_text(vol_stylize_label(m.vol_stylize_mode))
                    .show_ui(ui, |ui| {
                        for sm in [
                            engine_render_config::render_settings::VolumeStylizeMode::SceneDefault,
                            engine_render_config::render_settings::VolumeStylizeMode::Pixelized,
                        ] {
                            changed |= ui
                                .selectable_value(&mut m.vol_stylize_mode, sm, vol_stylize_label(sm))
                                .changed();
                        }
                    });
            }
            _ => {}
        }

        // ─── Group 3: Pixel Stylization ────────────────────────────
        ui.separator();
        ui.strong(t("inspector.pixel_material.pixel_stylization") /* Pixel Stylization */);
        let pal_label = |pm: MaterialPaletteMode| -> &'static str {
            match pm {
                MaterialPaletteMode::SceneDefault => t("inspector.pixel_material.scene_default") /* Scene Default */,
                MaterialPaletteMode::ColorRamp => t("inspector.pixel_material.color_ramp_4_step") /* Color Ramp (4-Step) */,
                MaterialPaletteMode::OklabPalette => t("inspector.pixel_material.oklab_palette") /* OKLab Palette */,
                MaterialPaletteMode::TrueColor => t("inspector.pixel_material.true_color") /* True Color */,
            }
        };
        egui::ComboBox::from_id_salt(("mat_pal_mode", id.0))
            .selected_text(pal_label(m.palette_mode))
            .show_ui(ui, |ui| {
                for pm in MaterialPaletteMode::ALL {
                    changed |= ui
                        .selectable_value(&mut m.palette_mode, pm, pal_label(pm))
                        .changed();
                }
            });

        ui.horizontal(|ui| {
            ui.label(t("inspector.pixel_material.ramp") /* Ramp: */);
            changed |= ui
                .add(egui::DragValue::new(&mut m.ramp_id).range(0..=7))
                .changed();
            ui.label(t("inspector.pixel_material.outline_id") /* Outline ID: */);
            changed |= ui
                .add(egui::DragValue::new(&mut m.outline_group_id).range(0..=65535))
                .changed();
        });

        egui::ComboBox::from_id_salt(("mat_fp", id.0))
            .selected_text(footprint_shape_label(m.footprint))
            .show_ui(ui, |ui| {
                for fp in FootprintShape::ALL {
                    changed |= ui
                        .selectable_value(&mut m.footprint, fp, footprint_shape_label(fp))
                        .changed();
                }
            });

        changed |= ui
            .add(egui::Slider::new(&mut m.opacity, 0.05..=1.0).text(t("inspector.pixel_material.opacity") /* Opacity */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut m.color_noise, 0.0..=0.4).text(t("inspector.pixel_material.color_noise") /* Color Noise */))
            .changed();

        egui::CollapsingHeader::new(t("inspector.pixel_material.pixel_stylize_rules") /* Pixel Stylize Rules */)
            .id_salt(("mat_stylize_rules", id.0))
            .show(ui, |ui| {
                egui::ComboBox::from_id_salt(("mat_dither_rule", id.0))
                    .selected_text(material_dither_rule_label(m.pixel_dither))
                    .show_ui(ui, |ui| {
                        for rule in engine_render_config::render_settings::MaterialDitherRule::ALL {
                            changed |= ui
                                .selectable_value(
                                    &mut m.pixel_dither,
                                    rule,
                                    material_dither_rule_label(rule),
                                )
                                .changed();
                        }
                    });
                let mut steps = m.pixel_shade_steps as i32;
                if ui
                    .add(
                        egui::Slider::new(&mut steps, 0..=16)
                            .text(t("inspector.pixel_material.shade_steps_0_default") /* Shade Steps (0=Default) */),
                    )
                    .changed()
                {
                    m.pixel_shade_steps = if steps == 1 { 2 } else { steps.clamp(0, 16) as u8 };
                    changed = true;
                }
                egui::ComboBox::from_id_salt(("mat_lit_edge", id.0))
                    .selected_text(lit_edge_mode_label(m.lit_edge_mode))
                    .show_ui(ui, |ui| {
                        for lm in engine_render_config::render_settings::LitEdgeMode::ALL {
                            changed |= ui
                                .selectable_value(
                                    &mut m.lit_edge_mode,
                                    lm,
                                    lit_edge_mode_label(lm),
                                )
                                .changed();
                        }
                    });
                if m.lit_edge_mode != engine_render_config::render_settings::LitEdgeMode::Off {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.pixel_material.edge_warm_color") /* Edge Warm Color */);
                        changed |= ui.color_edit_button_srgb(&mut m.lit_edge_color).changed();
                    });
                }
                changed |= ui
                    .add(
                        egui::Slider::new(&mut m.edge_dither_fade, 0.0..=1.0)
                            .text(t("inspector.pixel_material.silhouette_dither_fade") /* Silhouette Dither Fade */),
                    )
                    .changed();
            });

        if bp.has_comp("splat_asset") {
            changed |= ui
                .checkbox(&mut m.tint_override, t("inspector.pixel_material.override_imported_rgb") /* Override Imported RGB */)
                .changed();
        }

        ui.horizontal(|ui| {
            ui.label(t("inspector.pixel_material.surface") /* Surface: */);
            let mut surf = m.surface_material.clone().unwrap_or_default();
            if ui
                .add(
                    egui::TextEdit::singleline(&mut surf)
                        .hint_text(t("inspector.pixel_material.auto_stone_metal") /* auto (stone/metal...) */)
                        .desired_width(130.0),
                )
                .changed()
            {
                let trimmed = surf.trim().to_string();
                m.surface_material = if trimmed.is_empty() { None } else { Some(trimmed) };
                changed = true;
            }
        });

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("material", &(m))),
                coalesce_key: Some(format!("mat:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct MaterialPaletteInspector;

impl ComponentInspector for MaterialPaletteInspector {
    fn type_id(&self) -> &'static str {
        "material_palette"
    }
    fn title(&self) -> &'static str {
        "Material Palette (Per-Splat Slots)"
    }
    fn icon(&self) -> &'static str {
        "🎭"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("material_palette")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set(
            "material_palette",
            &MaterialPaletteComp {
                entries: vec![PixelMaterialComp::default()],
            },
        )
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("material_palette")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut pal) = bp.get_comp::<MaterialPaletteComp>("material_palette") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label(tf("inspector.material_palette.slots_entries_count", &[("entries_count", &pal.entries.len())]) /* Slots: {entries_count} */);
            if ui.small_button(t("inspector.material_palette.add_slot") /* + Add Slot */).clicked() {
                pal.entries.push(PixelMaterialComp::default());
                changed = true;
            }
            if !pal.entries.is_empty() && ui.small_button(t("inspector.material_palette.remove_last") /* - Remove Last */).clicked() {
                pal.entries.pop();
                changed = true;
            }
        });
        for (idx, entry) in pal.entries.iter_mut().enumerate() {
            ui.push_id(("mat_pal_slot", idx), |ui| {
                egui::CollapsingHeader::new(tf("inspector.material_palette.slot_idx_r_g_b", &[("idx", &idx), ("r", &format!("{:02X}", entry.color[0])), ("g", &format!("{:02X}", entry.color[1])), ("b", &format!("{:02X}", entry.color[2]))]) /* Slot {idx} (#{r}{g}{b}) */)
                    .id_salt(("mat_pal_hdr", id.0, idx))
                    .default_open(idx < 2)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(t("common.color") /* Color: */);
                            changed |= ui.color_edit_button_srgb(&mut entry.color).changed();
                            changed |= ui.checkbox(&mut entry.tint_override, t("inspector.material_palette.tint_override") /* Tint Override */).changed();
                        });
                        changed |= ui
                            .add(egui::Slider::new(&mut entry.roughness, 0.04..=1.0).text(t("common.roughness") /* Roughness */))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut entry.metallic, 0.0..=1.0).text(t("common.metallic") /* Metallic */))
                            .changed();
                        changed |= ui
                            .add(egui::Slider::new(&mut entry.emissive_intensity, 0.0..=8.0).text(t("inspector.material_palette.emissive_int") /* Emissive Int. */))
                            .changed();
                    });
            });
        }
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("material_palette", &pal)),
                coalesce_key: Some(format!("mat_pal:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 8. Procedural Animation (Shared!) ───────────────────────────

struct ProceduralAnimInspector;

impl ComponentInspector for ProceduralAnimInspector {
    fn type_id(&self) -> &'static str {
        "procedural_anim"
    }
    fn title(&self) -> &'static str {
        "Procedural Anim"
    }
    fn icon(&self) -> &'static str {
        "✨"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("anim")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("anim", &(ProceduralAnimComp {
                mode: AnimMode::BobFloat,
                speed: 1.8,
                range: 0.14,
            }))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("anim")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut a) = bp.get_comp::<ProceduralAnimComp>("anim") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let anim_label = |m: AnimMode| -> &'static str {
            match m {
                AnimMode::Static => t("inspector.procedural_anim.static") /* Static */,
                AnimMode::WindSway => t("inspector.procedural_anim.windsway") /* WindSway */,
                AnimMode::BobFloat => t("inspector.procedural_anim.bobfloat") /* BobFloat */,
                AnimMode::WaterFall => t("inspector.procedural_anim.waterfall") /* WaterFall */,
                AnimMode::OrbitSwirl => t("inspector.procedural_anim.orbitswirl") /* OrbitSwirl */,
                AnimMode::PulseBreath => t("inspector.procedural_anim.pulsebreath") /* PulseBreath */,
            }
        };
        egui::ComboBox::from_id_salt(("proc_anim", id.0))
            .selected_text(anim_label(a.mode))
            .show_ui(ui, |ui| {
                for m in [
                    AnimMode::Static,
                    AnimMode::WindSway,
                    AnimMode::BobFloat,
                    AnimMode::WaterFall,
                    AnimMode::OrbitSwirl,
                    AnimMode::PulseBreath,
                ] {
                    changed |= ui
                        .selectable_value(&mut a.mode, m, anim_label(m))
                        .changed();
                }
            });
        if a.mode != AnimMode::Static {
            changed |= ui
                .add(egui::Slider::new(&mut a.speed, 0.0..=8.0).text(t("inspector.procedural_anim.speed") /* Speed */))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut a.range, 0.0..=2.0).text(t("inspector.procedural_anim.range") /* Range */))
                .changed();
        }
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("anim", &(a))),
                coalesce_key: Some(format!("anim:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 9. MPM Physics Body ───────────────────────────

struct MpmBodyInspector;

impl ComponentInspector for MpmBodyInspector {
    fn type_id(&self) -> &'static str {
        "mpm_body"
    }
    fn title(&self) -> &'static str {
        "MPM Physics Body"
    }
    fn icon(&self) -> &'static str {
        "⚛"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("mpm_body")
    }
    fn add_default(&self, bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        let mut m = MpmBodyComp::default();
        if bp.has_comp("cloth") {
            m.material = MpmMaterialKind::Cloth;
            m.fill_interior = false;
        }
        EntityPatch::default().with_set("mpm_body", &(m))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("mpm_body")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut mpm) = bp.get_comp::<MpmBodyComp>("mpm_body") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        let mpm_mat_label = |mat: MpmMaterialKind| -> &'static str {
            match mat {
                MpmMaterialKind::Elastic => t("inspector.mpm_body.elastic") /* Elastic */,
                MpmMaterialKind::Fluid => t("inspector.mpm_body.fluid") /* Fluid */,
                MpmMaterialKind::Sand => t("inspector.mpm_body.sand") /* Sand */,
                MpmMaterialKind::Snow => t("inspector.mpm_body.snow") /* Snow */,
                MpmMaterialKind::DynamicRigid => t("inspector.mpm_body.dynamicrigid") /* DynamicRigid */,
                MpmMaterialKind::KinematicRigid => t("inspector.mpm_body.kinematicrigid") /* KinematicRigid */,
                MpmMaterialKind::Cloth => t("inspector.mpm_body.cloth") /* Cloth */,
                MpmMaterialKind::Smoke => t("inspector.mpm_body.smoke") /* Smoke */,
            }
        };
        egui::ComboBox::from_id_salt(("mpm_mat", id.0))
            .selected_text(mpm_mat_label(mpm.material))
            .show_ui(ui, |ui| {
                for mat in [
                    MpmMaterialKind::Elastic,
                    MpmMaterialKind::Fluid,
                    MpmMaterialKind::Sand,
                    MpmMaterialKind::Snow,
                    MpmMaterialKind::DynamicRigid,
                    MpmMaterialKind::KinematicRigid,
                    MpmMaterialKind::Cloth,
                    MpmMaterialKind::Smoke,
                ] {
                    changed |= ui
                        .selectable_value(&mut mpm.material, mat, mpm_mat_label(mat))
                        .changed();
                }
            });

        changed |= ui
            .add(egui::Slider::new(&mut mpm.density, 0.2..=5.0).text(t("inspector.mpm_body.density") /* Density */))
            .changed();
        changed |= ui
            .checkbox(&mut mpm.fill_interior, t("inspector.mpm_body.volumetric_interior_fill") /* Volumetric Interior Fill */)
            .changed();

        if !matches!(
            mpm.material,
            MpmMaterialKind::KinematicRigid | MpmMaterialKind::Cloth
        ) {
            changed |= ui
                .add(egui::Slider::new(&mut mpm.youngs_modulus, 100.0..=20000.0).text(t("inspector.mpm_body.young_e") /* Young E */))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut mpm.poissons_ratio, 0.05..=0.45).text(t("inspector.mpm_body.poisson") /* Poisson ν */))
                .changed();
        }

        match mpm.material {
            MpmMaterialKind::Snow => {
                changed |= ui
                    .add(egui::Slider::new(&mut mpm.yield_compress, 0.005..=0.15).text(t("inspector.mpm_body.yield_comp") /* Yield Comp */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut mpm.yield_stretch, 0.002..=0.08).text(t("inspector.mpm_body.yield_stretch") /* Yield Stretch */))
                    .changed();
            }
            MpmMaterialKind::Sand => {
                changed |= ui
                    .add(
                        egui::Slider::new(&mut mpm.friction_angle_deg, 10.0..=55.0)
                            .text(t("inspector.mpm_body.friction") /* Friction ° */),
                    )
                    .changed();
            }
            MpmMaterialKind::KinematicRigid => {
                ui.separator();
                ui.label(t("inspector.mpm_body.kinematic_motion") /* Kinematic Motion */);
                ui.horizontal(|ui| {
                    ui.label(t("inspector.mpm_body.lin_vel") /* Lin Vel */);
                    changed |= drag_vec3(ui, &mut mpm.kinematic_vel, 0.05);
                });
                ui.horizontal(|ui| {
                    ui.label(t("inspector.mpm_body.osc_amp") /* Osc Amp */);
                    changed |= drag_vec3(ui, &mut mpm.kinematic_osc_amp, 0.05);
                });
                changed |= ui
                    .add(egui::Slider::new(&mut mpm.kinematic_osc_freq, 0.0..=10.0).text(t("inspector.mpm_body.osc_freq") /* Osc Freq */))
                    .changed();
            }
            _ => {}
        }

        if mpm.material != MpmMaterialKind::KinematicRigid {
            ui.horizontal(|ui| {
                ui.label(t("inspector.mpm_body.init_vel") /* Init Vel */);
                changed |= drag_vec3(ui, &mut mpm.initial_velocity, 0.05);
            });
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("mpm_body", &(mpm))),
                coalesce_key: Some(format!("mpm:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 10. Force Field ───────────────────────────

struct ForceFieldInspector;

impl ComponentInspector for ForceFieldInspector {
    fn type_id(&self) -> &'static str {
        "force_field"
    }
    fn title(&self) -> &'static str {
        "Force Field"
    }
    fn icon(&self) -> &'static str {
        "〰"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("force_field")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("force_field", &(ForceFieldComp {
                kind: ForceFieldKind::Wind,
                strength: 9.0,
                radius: 4.0,
                direction: [1.0, 0.1, 0.2],
                enabled: true,
            }))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("force_field")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut ff) = bp.get_comp::<ForceFieldComp>("force_field") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        changed |= ui.checkbox(&mut ff.enabled, t("common.enabled") /* Enabled */).changed();
        let ff_label = |k: ForceFieldKind| -> &'static str {
            match k {
                ForceFieldKind::Wind => t("inspector.force_field.wind") /* Wind */,
                ForceFieldKind::Vortex => t("inspector.force_field.vortex") /* Vortex */,
                ForceFieldKind::RadialExplosion => t("inspector.force_field.radialexplosion") /* RadialExplosion */,
                ForceFieldKind::GravityZone => t("inspector.force_field.gravityzone") /* GravityZone */,
            }
        };
        egui::ComboBox::from_id_salt(("ff_kind", id.0))
            .selected_text(ff_label(ff.kind))
            .show_ui(ui, |ui| {
                for k in [
                    ForceFieldKind::Wind,
                    ForceFieldKind::Vortex,
                    ForceFieldKind::RadialExplosion,
                    ForceFieldKind::GravityZone,
                ] {
                    changed |= ui
                        .selectable_value(&mut ff.kind, k, ff_label(k))
                        .changed();
                }
            });
        changed |= ui
            .add(egui::Slider::new(&mut ff.strength, -30.0..=30.0).text(t("common.strength") /* Strength */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut ff.radius, 0.4..=25.0).text(t("inspector.force_field.radius") /* Radius */))
            .changed();
        if matches!(ff.kind, ForceFieldKind::Wind | ForceFieldKind::GravityZone) {
            ui.horizontal(|ui| {
                ui.label(t("inspector.force_field.dir") /* Dir */);
                changed |= drag_vec3(ui, &mut ff.direction, 0.05);
            });
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("force_field", &(ff))),
                coalesce_key: Some(format!("ff:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 11. Directional Light ───────────────────────────

struct DirectionalLightInspector;

impl ComponentInspector for DirectionalLightInspector {
    fn type_id(&self) -> &'static str {
        "directional_light"
    }
    fn title(&self) -> &'static str {
        "Directional Light"
    }
    fn icon(&self) -> &'static str {
        "☀"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("directional_light")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("directional_light", &(DirectionalLightComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("directional_light")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut dl) = bp.get_comp::<DirectionalLightComp>("directional_light") else {
            return ComponentEditOut::default();
        };
        let mut light_changed = false;
        let mut angle_changed = false;

        light_changed |= ui.checkbox(&mut dl.enabled, t("common.enabled") /* Enabled */).changed();

        let (mut az_deg, mut el_deg) = sun_angles_from_transform(&bp.transform);
        angle_changed |= ui
            .add(egui::Slider::new(&mut az_deg, -180.0..=180.0).text(t("inspector.directional_light.sun_azimuth") /* Sun Azimuth ° */))
            .on_hover_text(t("inspector.directional_light.synced_2_way_transform_y") /* Synced 2-way with Transform Y rotation */)
            .changed();
        angle_changed |= ui
            .add(egui::Slider::new(&mut el_deg, 5.0..=89.0).text(t("inspector.directional_light.sun_elevation") /* Sun Elevation ° */))
            .on_hover_text(t("inspector.directional_light.synced_2_way_transform_x") /* Synced 2-way with Transform X rotation */)
            .changed();

        light_changed |= ui
            .add(egui::Slider::new(&mut dl.intensity, 0.0..=1.5).text(t("inspector.directional_light.relight_intensity") /* Relight Intensity */))
            .changed();
        light_changed |= ui
            .add(egui::Slider::new(&mut dl.ambient, 0.0..=1.0).text(t("inspector.directional_light.ambient") /* Ambient */))
            .changed();
        ui.horizontal(|ui| {
            ui.label(t("inspector.directional_light.tint") /* Tint: */);
            let mut rgb = [
                (dl.color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                (dl.color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                (dl.color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
            ];
            if ui.color_edit_button_srgb(&mut rgb).changed() {
                dl.color = [
                    rgb[0] as f32 / 255.0,
                    rgb[1] as f32 / 255.0,
                    rgb[2] as f32 / 255.0,
                ];
                light_changed = true;
            }
        });
        light_changed |= ui
            .checkbox(&mut dl.cast_shadows, t("inspector.directional_light.cast_shadows_cluster_bvh_rt") /* Cast Shadows (Cluster-BVH RT) */)
            .on_hover_text(t("inspector.directional_light.directional_sun_shadows_use_2") /* Directional sun shadows use 2-level Cluster-BVH Ray-Gaussian tracing. */)
            .changed();
        if dl.cast_shadows {
            light_changed |= ui
                .add(egui::Slider::new(&mut dl.shadow_bias, 0.0..=0.10).text(t("inspector.directional_light.depth_bias_t_min") /* Depth Bias (t_min) */))
                .on_hover_text(t("inspector.directional_light.minimum_ray_t_min_along") /* Minimum ray t_min along sun direction (overrides RenderSettings when non-default). */)
                .changed();
            light_changed |= ui
                .add(egui::Slider::new(&mut dl.normal_bias, 0.0..=2.0).text(t("inspector.directional_light.normal_bias") /* Normal Bias */))
                .on_hover_text(t("inspector.directional_light.ray_origin_offset_along_surface") /* Ray origin offset along surface normal (overrides RenderSettings when non-default). */)
                .changed();
            let mut pcss_override = dl.pcss_light_size.is_some();
            if ui
                .checkbox(&mut pcss_override, t("inspector.directional_light.override_rt_sun_light_size") /* Override RT Sun Light Size */)
                .on_hover_text(t("inspector.directional_light.override_sun_cone_angular_softness") /* Override sun cone angular softness (0.0 = deterministic hard rays, zero temporal jitter). */)
                .changed()
            {
                dl.pcss_light_size = if pcss_override { Some(0.05) } else { None };
                light_changed = true;
            }
            if let Some(ref mut sz) = dl.pcss_light_size {
                light_changed |= ui
                    .add(egui::Slider::new(sz, 0.0..=2.0).text(t("inspector.directional_light.rt_sun_light_size") /* RT Sun Light Size */))
                    .changed();
            }
            ui.add_enabled(
                false,
                egui::Slider::new(&mut dl.cascade_count, 1..=2).text(t("inspector.directional_light.cascades_legacy_csm") /* Cascades (Legacy CSM) */),
            )
            .on_disabled_hover_text(t("inspector.directional_light.legacy_csm_field_retained_scene") /* Legacy CSM field retained for scene compatibility; directional shadows now use Cluster-BVH RT. */);
        }
        ui.separator();
        ui.strong(t("inspector.directional_light.gobo_light_cookie") /* Gobo / Light Cookie */);
        ui.horizontal(|ui| {
            ui.label("URI:");
            light_changed |= ui.text_edit_singleline(&mut dl.cookie_uri).changed();
        });
        light_changed |= ui
            .add(egui::Slider::new(&mut dl.cookie_strength, 0.0..=1.0).text(t("inspector.directional_light.cookie_strength") /* Cookie Strength */))
            .changed();
        ui.horizontal(|ui| {
            ui.label(t("inspector.directional_light.scale") /* Scale: */);
            light_changed |= ui
                .add(egui::DragValue::new(&mut dl.cookie_scale[0]).speed(0.05).range(0.01..=64.0))
                .changed();
            light_changed |= ui
                .add(egui::DragValue::new(&mut dl.cookie_scale[1]).speed(0.05).range(0.01..=64.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.directional_light.scroll") /* Scroll: */);
            light_changed |= ui
                .add(egui::DragValue::new(&mut dl.cookie_scroll[0]).speed(0.02))
                .changed();
            light_changed |= ui
                .add(egui::DragValue::new(&mut dl.cookie_scroll[1]).speed(0.02))
                .changed();
        });
        light_changed |= ui
            .add(egui::Slider::new(&mut dl.cookie_rotation_deg, -180.0..=180.0).text(t("inspector.directional_light.cookie_rot") /* Cookie Rot ° */))
            .changed();
        let preview_tr = if angle_changed {
            transform_with_sun_angles(&bp.transform, az_deg, el_deg)
        } else {
            bp.transform
        };
        let sun = preview_tr
            .to_mat4()
            .transform_vector3(Vec3::Z)
            .normalize_or_zero();
        ui.small(tf("inspector.directional_light.sun_dir_x_y_z", &[("x", &format!("{:.2}", sun.x)), ("y", &format!("{:.2}", sun.y)), ("z", &format!("{:.2}", sun.z))]) /* Sun Dir: ({x}, {y}, {z}) */);

        if light_changed || angle_changed {
            let mut patch = EntityPatch {
                transform: if angle_changed { Some(preview_tr) } else { None },
                ..Default::default()
            };
            if light_changed {
                patch.set_comp("directional_light", &dl);
            }
            ComponentEditOut {
                patch: Some(patch),
                coalesce_key: Some(if angle_changed && !light_changed {
                    format!("dir_light_angle:{}", id.0)
                } else {
                    format!("dir_light:{}", id.0)
                }),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 11b. Point Light ───────────────────────────

struct PointLightInspector;

impl ComponentInspector for PointLightInspector {
    fn type_id(&self) -> &'static str {
        "point_light"
    }
    fn title(&self) -> &'static str {
        "Point Light"
    }
    fn icon(&self) -> &'static str {
        "💡"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("point_light")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("point_light", &(PointLightComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("point_light")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut pl) = bp.get_comp::<PointLightComp>("point_light") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut pl.enabled, t("common.enabled") /* Enabled */).changed();
        changed |= edit_rgb_f32(ui, t("common.color") /* Color: */, &mut pl.color);
        changed |= ui
            .add(egui::Slider::new(&mut pl.intensity, 0.0..=60.0).text(t("common.intensity") /* Intensity */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut pl.radius, 0.2..=40.0).text(t("inspector.point_light.atten_radius") /* Atten Radius */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut pl.source_radius, 0.0..=2.0).text(t("inspector.point_light.source_radius") /* Source Radius */))
            .changed();
        changed |= ui
            .checkbox(&mut pl.use_inverse_squared, t("inspector.point_light.inverse_squared_falloff") /* Inverse-Squared Falloff */)
            .changed();
        if !pl.use_inverse_squared {
            changed |= ui
                .add(egui::Slider::new(&mut pl.falloff_exponent, 0.5..=8.0).text(t("inspector.point_light.falloff_exp") /* Falloff Exp */))
                .changed();
        }
        changed |= ui
            .checkbox(&mut pl.cast_shadows, t("inspector.point_light.cast_cube_shadows_atlas") /* Cast Cube Shadows (Atlas) */)
            .changed();

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("point_light", &(pl))),
                coalesce_key: Some(format!("point_light:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 11c. Spot Light ───────────────────────────

struct SpotLightInspector;

impl ComponentInspector for SpotLightInspector {
    fn type_id(&self) -> &'static str {
        "spot_light"
    }
    fn title(&self) -> &'static str {
        "Spot Light"
    }
    fn icon(&self) -> &'static str {
        "🔦"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("spot_light")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("spot_light", &(SpotLightComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("spot_light")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut sl) = bp.get_comp::<SpotLightComp>("spot_light") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut sl.enabled, t("common.enabled") /* Enabled */).changed();
        changed |= edit_rgb_f32(ui, t("common.color") /* Color: */, &mut sl.color);
        changed |= ui
            .add(egui::Slider::new(&mut sl.intensity, 0.0..=80.0).text(t("common.intensity") /* Intensity */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut sl.radius, 0.5..=50.0).text(t("inspector.spot_light.range") /* Range */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut sl.inner_cone_deg, 1.0..=80.0).text(t("inspector.spot_light.inner_cone") /* Inner Cone ° */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut sl.outer_cone_deg, 2.0..=88.0).text(t("inspector.spot_light.outer_cone") /* Outer Cone ° */))
            .changed();
        if sl.inner_cone_deg > sl.outer_cone_deg - 0.5 {
            sl.outer_cone_deg = (sl.inner_cone_deg + 0.5).min(88.0);
        }
        changed |= ui
            .add(egui::Slider::new(&mut sl.source_radius, 0.0..=2.0).text(t("inspector.spot_light.source_radius") /* Source Radius */))
            .changed();
        changed |= ui
            .checkbox(&mut sl.cast_shadows, t("inspector.spot_light.cast_spot_shadow_atlas") /* Cast Spot Shadow (Atlas) */)
            .changed();
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(t("inspector.spot_light.gobo_cookie_uri") /* Gobo / Cookie URI: */);
            changed |= ui
                .add(
                    egui::TextEdit::singleline(&mut sl.cookie_uri)
                        .hint_text("gobo.png / .mp4 / dyn://slot")
                        .desired_width(170.0),
                )
                .changed();
        });
        if !sl.cookie_uri.trim().is_empty() {
            changed |= ui
                .add(
                    egui::Slider::new(&mut sl.cookie_rotation_deg, 0.0..=360.0)
                        .text(t("inspector.spot_light.gobo_rotation") /* Gobo Rotation ° */),
                )
                .changed();
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("spot_light", &(sl))),
                coalesce_key: Some(format!("spot_light:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 11d. Rect Area Light ───────────────────────────

struct RectLightInspector;

impl ComponentInspector for RectLightInspector {
    fn type_id(&self) -> &'static str {
        "rect_light"
    }
    fn title(&self) -> &'static str {
        "Area Light (LTC)"
    }
    fn icon(&self) -> &'static str {
        "▭"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("rect_light")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("rect_light", &(RectLightComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("rect_light")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        use engine_ecs::components::{AreaLightShadowMode, AreaLightShape};
        let Some(mut rl) = bp.get_comp::<RectLightComp>("rect_light") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut rl.enabled, t("common.enabled") /* Enabled */).changed();

        let area_shape_label = |sh: AreaLightShape| -> &'static str {
            match sh {
                AreaLightShape::Rect => t("inspector.rect_light.rect") /* Rect */,
                AreaLightShape::Disk => t("inspector.rect_light.disk") /* Disk */,
                AreaLightShape::Tube => t("inspector.rect_light.tube") /* Tube */,
            }
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.rect_light.shape") /* Shape: */);
            egui::ComboBox::from_id_salt(("area_shape", id.0))
                .selected_text(area_shape_label(rl.shape))
                .show_ui(ui, |ui| {
                    changed |= ui.selectable_value(&mut rl.shape, AreaLightShape::Rect, area_shape_label(AreaLightShape::Rect)).changed();
                    changed |= ui.selectable_value(&mut rl.shape, AreaLightShape::Disk, area_shape_label(AreaLightShape::Disk)).changed();
                    changed |= ui.selectable_value(&mut rl.shape, AreaLightShape::Tube, area_shape_label(AreaLightShape::Tube)).changed();
                });
        });

        changed |= edit_rgb_f32(ui, t("common.color") /* Color: */, &mut rl.color);
        changed |= ui
            .add(egui::Slider::new(&mut rl.intensity, 0.0..=50.0).text(t("common.intensity") /* Intensity */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut rl.radius, 0.5..=60.0).text(t("inspector.rect_light.range") /* Range */))
            .changed();

        match rl.shape {
            AreaLightShape::Rect => {
                changed |= ui
                    .add(egui::Slider::new(&mut rl.width, 0.05..=20.0).text(t("common.width") /* Width */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut rl.height, 0.05..=20.0).text(t("common.height") /* Height */))
                    .changed();
            }
            AreaLightShape::Disk => {
                changed |= ui
                    .add(egui::Slider::new(&mut rl.width, 0.05..=20.0).text(t("inspector.rect_light.diameter_x") /* Diameter X */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut rl.height, 0.05..=20.0).text(t("inspector.rect_light.diameter_y") /* Diameter Y */))
                    .changed();
            }
            AreaLightShape::Tube => {
                changed |= ui
                    .add(egui::Slider::new(&mut rl.width, 0.1..=20.0).text(t("inspector.rect_light.length") /* Length */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut rl.tube_radius, 0.01..=2.0).text(t("inspector.rect_light.tube_radius") /* Tube Radius */))
                    .changed();
            }
        }

        if rl.shape != AreaLightShape::Tube {
            changed |= ui.checkbox(&mut rl.two_sided, t("inspector.rect_light.two_sided") /* Two-Sided */).changed();
            changed |= ui
                .add(egui::Slider::new(&mut rl.barn_door_angle_deg, 10.0..=88.0).text(t("inspector.rect_light.barn_door_angle") /* Barn Door Angle */))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut rl.barn_door_length, 0.0..=4.0).text(t("inspector.rect_light.barn_door_length") /* Barn Door Length */))
                .changed();
        }

        changed |= ui.checkbox(&mut rl.cast_shadows, t("inspector.rect_light.cast_shadows") /* Cast Shadows */).changed();
        let area_shadow_label = |sm: AreaLightShadowMode| -> &'static str {
            match sm {
                AreaLightShadowMode::Auto => t("inspector.rect_light.auto_atlas_voxel") /* Auto (Atlas + Voxel) */,
                AreaLightShadowMode::AtlasPcss => t("inspector.rect_light.atlas_soft_pcss") /* Atlas Soft PCSS */,
                AreaLightShadowMode::VoxelCone => t("inspector.rect_light.surfel_voxel_cone") /* Surfel Voxel Cone */,
                AreaLightShadowMode::None => t("inspector.rect_light.none") /* None */,
            }
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.rect_light.shadow_mode") /* Shadow Mode: */);
            egui::ComboBox::from_id_salt(("area_shadow_mode", id.0))
                .selected_text(area_shadow_label(rl.shadow_mode))
                .show_ui(ui, |ui| {
                    changed |= ui
                        .selectable_value(&mut rl.shadow_mode, AreaLightShadowMode::Auto, area_shadow_label(AreaLightShadowMode::Auto))
                        .changed();
                    changed |= ui
                        .selectable_value(&mut rl.shadow_mode, AreaLightShadowMode::AtlasPcss, area_shadow_label(AreaLightShadowMode::AtlasPcss))
                        .changed();
                    changed |= ui
                        .selectable_value(&mut rl.shadow_mode, AreaLightShadowMode::VoxelCone, area_shadow_label(AreaLightShadowMode::VoxelCone))
                        .changed();
                    changed |= ui
                        .selectable_value(&mut rl.shadow_mode, AreaLightShadowMode::None, area_shadow_label(AreaLightShadowMode::None))
                        .changed();
                });
        });
        if rl.shadow_mode != AreaLightShadowMode::None {
            changed |= ui
                .add(egui::Slider::new(&mut rl.voxel_shadow_strength, 0.0..=1.0).text(t("inspector.rect_light.voxel_shadow_strength") /* Voxel Shadow Strength */))
                .changed();
        }

        ui.separator();
        ui.horizontal(|ui| {
            ui.label(t("inspector.rect_light.texture_video_uri") /* Texture / Video URI: */);
            changed |= ui
                .add(
                    egui::TextEdit::singleline(&mut rl.texture_uri)
                        .hint_text("screen.mp4 / .gif / .png / dyn://slot")
                        .desired_width(170.0),
                )
                .changed();
        });
        if rl.texture_uri.trim().is_empty() && bp.has_comp("video_source") {
            ui.small(t("inspector.rect_light.auto_linked_same_entity_videosourcecomp") /* ↳ Auto-linked to same-entity VideoSourceComp */);
        }
        if !rl.texture_uri.trim().is_empty() || bp.has_comp("video_source") {
            ui.horizontal(|ui| {
                ui.label(t("inspector.rect_light.uv_scale") /* UV Scale: */);
                changed |= ui
                    .add(egui::DragValue::new(&mut rl.texture_uv_scale[0]).speed(0.05).prefix("U:"))
                    .changed();
                changed |= ui
                    .add(egui::DragValue::new(&mut rl.texture_uv_scale[1]).speed(0.05).prefix("V:"))
                    .changed();
            });
        }

        changed |= ui
            .checkbox(&mut rl.visible_to_camera, t("inspector.rect_light.visible_to_camera_emissive") /* Visible to Camera (Emissive) */)
            .changed();
        if rl.visible_to_camera {
            changed |= ui
                .add(
                    egui::Slider::new(&mut rl.camera_visibility_scale, 0.0..=10.0)
                        .text(t("inspector.rect_light.camera_brightness") /* Camera Brightness */),
                )
                .changed();
            changed |= ui
                .add(
                    egui::Slider::new(&mut rl.softbox_vignette, 0.0..=1.0)
                        .text(t("inspector.rect_light.softbox_vignette") /* Softbox Vignette */),
                )
                .changed();
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("rect_light", &(rl))),
                coalesce_key: Some(format!("rect_light:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 11e. Sky Light (IBL / L2 SH) ───────────────────────────

struct SkyLightInspector;

impl ComponentInspector for SkyLightInspector {
    fn type_id(&self) -> &'static str {
        "sky_light"
    }
    fn title(&self) -> &'static str {
        "Sky Light (L2 SH + IBL)"
    }
    fn icon(&self) -> &'static str {
        "☁"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("sky_light")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("sky_light", &(SkyLightComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("sky_light")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut sky) = bp.get_comp::<SkyLightComp>("sky_light") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut sky.enabled, t("common.enabled") /* Enabled */).changed();
        let sky_mode_label = |m: SkyLightMode| -> &'static str {
            match m {
                SkyLightMode::ThreeStopGradient => t("inspector.sky_light.threestopgradient") /* ThreeStopGradient */,
                SkyLightMode::ProceduralAtmosphere => t("inspector.sky_light.proceduralatmosphere") /* ProceduralAtmosphere */,
            }
        };
        egui::ComboBox::from_id_salt(("sky_mode", id.0))
            .selected_text(sky_mode_label(sky.mode))
            .show_ui(ui, |ui| {
                for m in [SkyLightMode::ThreeStopGradient, SkyLightMode::ProceduralAtmosphere] {
                    changed |= ui
                        .selectable_value(&mut sky.mode, m, sky_mode_label(m))
                        .changed();
                }
            });
        changed |= ui
            .add(egui::Slider::new(&mut sky.intensity, 0.0..=3.0).text(t("inspector.sky_light.intensity") /* Intensity */))
            .changed();
        changed |= edit_rgb_f32(ui, t("inspector.sky_light.zenith") /* Zenith: */, &mut sky.zenith_color);
        changed |= edit_rgb_f32(ui, t("inspector.sky_light.horizon") /* Horizon: */, &mut sky.horizon_color);
        changed |= edit_rgb_f32(ui, t("inspector.sky_light.ground") /* Ground: */, &mut sky.ground_color);

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("sky_light", &(sky))),
                coalesce_key: Some(format!("sky_light:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 12. Camera ───────────────────────────

struct CameraInspector;

impl ComponentInspector for CameraInspector {
    fn type_id(&self) -> &'static str {
        "camera"
    }
    fn title(&self) -> &'static str {
        "Camera"
    }
    fn icon(&self) -> &'static str {
        "📷"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("camera")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("camera", &(CameraComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("camera")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut cam) = bp.get_comp::<CameraComp>("camera") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut changed = false;
        let mut aligned_transform: Option<Transform> = None;

        ui.add_enabled_ui(!is_playing, |ui| {
            changed |= ui.checkbox(&mut cam.is_primary, t("inspector.camera.primary_game_camera") /* Primary Game Camera */).changed();
            ui.horizontal(|ui| {
                ui.label(t("inspector.camera.projection") /* Projection: */);
                changed |= ui
                    .radio_value(
                        &mut cam.projection,
                        ProjectionMode::Orthographic,
                        projection_mode_label(ProjectionMode::Orthographic),
                    )
                    .changed();
                changed |= ui
                    .radio_value(
                        &mut cam.projection,
                        ProjectionMode::Perspective,
                        projection_mode_label(ProjectionMode::Perspective),
                    )
                    .changed();
            });
            match cam.projection {
                ProjectionMode::Orthographic => {
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut cam.ortho_half_height, 0.4..=25.0)
                                .text(t("inspector.camera.ortho_half_h") /* Ortho Half-H */),
                        )
                        .changed();
                }
                ProjectionMode::Perspective => {
                    changed |= ui
                        .add(egui::Slider::new(&mut cam.fov_y_deg, 18.0..=100.0).text(t("inspector.camera.fov_y") /* FOV Y ° */))
                        .changed();
                }
            }
            changed |= ui
                .add(egui::Slider::new(&mut cam.focus_distance, 0.5..=60.0).text(t("inspector.camera.focus_dist") /* Focus Dist */))
                .changed();
            ui.horizontal(|ui| {
                ui.label(t("inspector.camera.clip") /* Clip: */);
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut cam.near)
                            .speed(0.05)
                            .range(0.01..=50.0)
                            .prefix(t("inspector.camera.near") /* Near: */),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut cam.far)
                            .speed(1.0)
                            .range(2.0..=500.0)
                            .prefix(t("inspector.camera.far") /* Far: */),
                    )
                    .changed();
            });
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!is_playing, egui::Button::new(t("inspector.camera.align_to_viewport") /* 📷 Align to Viewport */))
                .on_hover_text(t("inspector.camera.copy_free_editor_viewport_camera") /* Copy the free Editor Viewport camera position, angle, and projection into this Camera entity */)
                .clicked()
            {
                let (aligned_tr, new_cam) = camera_transform_and_comp_from_orbit(
                    &ui_state.viewport_ctx.editor_camera,
                    &cam,
                    ui_state.viewport_ctx.parent_global,
                    bp.transform.scale,
                );
                aligned_transform = Some(aligned_tr);
                cam = new_cam;
                changed = true;
            }

            let is_this_previewed = ui_state.viewport_ctx.preview_game_camera
                && ui_state.viewport_ctx.active_primary_camera_id == Some(id);
            let is_active_primary = ui_state.viewport_ctx.active_in_hierarchy
                && ui_state.viewport_ctx.active_primary_camera_id == Some(id);
            if ui
                .add_enabled(
                    is_active_primary,
                    egui::SelectableLabel::new(is_this_previewed, t("inspector.camera.preview") /* 👁 Preview */),
                )
                .on_hover_text(if is_active_primary {
                    t("inspector.camera.toggle_live_viewport_preview_through") /* Toggle live Viewport preview through this Camera entity */
                } else {
                    t("inspector.camera.activate_this_entity_make_it") /* Activate this entity and make it the active Primary Game Camera to preview */
                })
                .clicked()
            {
                ui_state.pending_preview_game_camera = Some(!is_this_previewed);
            }
        });

        if !is_playing && changed {
            ComponentEditOut {
                patch: Some(EntityPatch { transform: aligned_transform,
..Default::default() }.with_set("camera", &(cam))),
                coalesce_key: if aligned_transform.is_some() {
                    None
                } else {
                    Some(format!("cam_comp:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 13. Ability System (Unreal GAS) ───────────────────────────

struct AbilitySystemInspector;

impl ComponentInspector for AbilitySystemInspector {
    fn type_id(&self) -> &'static str {
        "ability_system"
    }
    fn title(&self) -> &'static str {
        "Ability System (GAS)"
    }
    fn icon(&self) -> &'static str {
        "⚡"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("ability_system")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("ability_system", &(AbilitySystemComp::combat_starter(100.0, 100.0, 20.0)))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("ability_system")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut asc) = bp.get_comp::<AbilitySystemComp>("ability_system") else {
            return ComponentEditOut::default();
        };

        // ── Live GAS Debugger (Play Mode) ──
        if ui_state.viewport_ctx.is_playing {
            if let Some(snap) = ui_state.viewport_ctx.gas_snapshot.clone() {
                ui.colored_label(
                    egui::Color32::from_rgb(110, 235, 145),
                    t("inspector.ability_system.live_gas_debugger_play_mode") /* ● Live GAS Debugger (Play Mode) */,
                );

                // Health & Mana visual bars
                if let (Some(&(_, hp)), Some(&(_, max_hp))) = (
                    snap.attributes.get("Health"),
                    snap.attributes.get("MaxHealth"),
                ) {
                    let frac = if max_hp > 1e-4 {
                        (hp / max_hp).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let fill = if frac > 0.5 {
                        egui::Color32::from_rgb(70, 205, 110)
                    } else if frac > 0.25 {
                        egui::Color32::from_rgb(235, 180, 60)
                    } else {
                        egui::Color32::from_rgb(235, 75, 75)
                    };
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .fill(fill)
                            .text(format!("HP: {:.1} / {:.1}", hp, max_hp)),
                    );
                }
                if let (Some(&(_, mp)), Some(&(_, max_mp))) = (
                    snap.attributes.get("Mana"),
                    snap.attributes.get("MaxMana"),
                ) {
                    if max_mp > 0.0 {
                        let frac = (mp / max_mp).clamp(0.0, 1.0);
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .fill(egui::Color32::from_rgb(65, 175, 240))
                                .text(format!("MP: {:.1} / {:.1}", mp, max_mp)),
                        );
                    }
                }

                ui.add_space(4.0);
                egui::Grid::new(("gas_live_attrs", id.0))
                    .striped(true)
                    .num_columns(3)
                    .show(ui, |ui| {
                        ui.strong(t("inspector.ability_system.attribute") /* Attribute */);
                        ui.strong(t("inspector.ability_system.base") /* Base */);
                        ui.strong(t("inspector.ability_system.current") /* Current */);
                        ui.end_row();
                        for (name, &(base, cur)) in &snap.attributes {
                            ui.label(name);
                            ui.label(format!("{base:.1}"));
                            let delta = cur - base;
                            let txt = if delta.abs() > 1e-3 {
                                let col = if delta > 0.0 {
                                    egui::Color32::from_rgb(100, 235, 140)
                                } else {
                                    egui::Color32::from_rgb(245, 110, 110)
                                };
                                egui::RichText::new(format!("{cur:.1} ({delta:+.1})")).color(col)
                            } else {
                                egui::RichText::new(format!("{cur:.1}"))
                            };
                            ui.label(txt);
                            ui.end_row();
                        }
                    });

                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.strong(t("inspector.ability_system.tags") /* Tags: */);
                    if snap.active_tags.is_empty() {
                        ui.weak(t("inspector.ability_system.none") /* (none) */);
                    } else {
                        for (t, cnt) in &snap.active_tags {
                            let col = if t.starts_with("State.Debuff") {
                                egui::Color32::from_rgb(245, 110, 110)
                            } else if t.starts_with("Cooldown") {
                                egui::Color32::from_rgb(240, 195, 85)
                            } else if t.starts_with("State.Buff") {
                                egui::Color32::from_rgb(105, 225, 140)
                            } else {
                                egui::Color32::from_rgb(155, 195, 240)
                            };
                            ui.colored_label(col, format!("[{t} ×{cnt}]"));
                        }
                    }
                });
                ui.horizontal(|ui| {
                    let has_stun = snap
                        .active_tags
                        .iter()
                        .any(|(t, _)| t == "State.Debuff.Stun");
                    if ui
                        .small_button(t("inspector.ability_system.loose_stun") /* + Loose Stun */)
                        .on_hover_text(t("inspector.ability_system.add_loose_state_debuff_stun") /* Add loose State.Debuff.Stun tag to test ability interruption */)
                        .clicked()
                    {
                        ui_state.pending_extra_commands.push((
                            EngineCommand::GasAddTag {
                                entity: id,
                                tag: GameplayTag::new("State.Debuff.Stun"),
                            },
                            None,
                        ));
                    }
                    if has_stun
                        && ui
                            .small_button(t("inspector.ability_system.loose_stun_2") /* - Loose Stun */)
                            .on_hover_text(t("inspector.ability_system.remove_loose_state_debuff_stun") /* Remove loose State.Debuff.Stun tag (GE-granted stuns expire with their effect) */)
                            .clicked()
                    {
                        ui_state.pending_extra_commands.push((
                            EngineCommand::GasRemoveTag {
                                entity: id,
                                tag: GameplayTag::new("State.Debuff.Stun"),
                            },
                            None,
                        ));
                    }
                });

                if !snap.active_effects.is_empty() {
                    ui.add_space(4.0);
                    ui.strong(t("inspector.ability_system.active_effects") /* Active Effects: */);
                    for eff in &snap.active_effects {
                        ui.horizontal(|ui| {
                            let label = if eff.infinite {
                                format!("{} (×{}, ∞)", eff.id, eff.stacks)
                            } else {
                                format!(
                                    "{} (×{}, {:.1}s / {:.1}s)",
                                    eff.id, eff.stacks, eff.remaining_duration, eff.total_duration
                                )
                            };
                            ui.label(label);
                            if eff.inhibited {
                                ui.colored_label(
                                    egui::Color32::from_rgb(190, 160, 90),
                                    t("inspector.ability_system.inhibited") /* [INHIBITED] */,
                                );
                            }
                        });
                        if !eff.infinite && eff.total_duration > 1e-4 {
                            let frac = (eff.remaining_duration / eff.total_duration).clamp(0.0, 1.0);
                            ui.add(egui::ProgressBar::new(frac).desired_height(6.0));
                        }
                    }
                }

                if !snap.granted_abilities.is_empty() {
                    ui.add_space(4.0);
                    ui.strong(t("inspector.ability_system.granted_abilities") /* Granted Abilities: */);
                    for ab in &snap.granted_abilities {
                        ui.horizontal(|ui| {
                            if let Some(ref key) = ab.input_key {
                                ui.colored_label(
                                    egui::Color32::from_rgb(130, 210, 255),
                                    format!("[{}]", key.to_ascii_uppercase()),
                                );
                            }
                            ui.label(&ab.id);
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let btn = ui.add_enabled(
                                        ab.can_activate,
                                        egui::Button::new(t("inspector.ability_system.activate") /* ▶ Activate */).small(),
                                    );
                                    let tip = ab.failure_reason.as_deref().unwrap_or(t("inspector.ability_system.activate_gameplayability_now") /* Activate GameplayAbility now */);
                                    if btn.on_hover_text(tip).clicked() {
                                        ui_state.pending_extra_commands.push((
                                            EngineCommand::GasActivateAbility {
                                                entity: id,
                                                ability_id: ab.id.clone(),
                                                target: None,
                                            },
                                            None,
                                        ));
                                    }
                                },
                            );
                        });
                        if ab.cooldown_remaining > 1e-3 && ab.cooldown_total > 1e-4 {
                            let frac = (ab.cooldown_remaining / ab.cooldown_total).clamp(0.0, 1.0);
                            ui.add(
                                egui::ProgressBar::new(frac)
                                    .fill(egui::Color32::from_rgb(235, 175, 65))
                                    .desired_height(12.0)
                                    .text(tf("inspector.ability_system.cd_cooldown_remaining_s", &[("cooldown_remaining", &format!("{:.1}", ab.cooldown_remaining))]) /* CD {cooldown_remaining}s */),
                            );
                        }
                    }
                }
                return ComponentEditOut::default();
            }
        }

        // ── Edit Mode Authoring UI ──
        let mut changed = false;
        ui.strong(t("inspector.ability_system.initial_attributes") /* Initial Attributes: */);
        let attr_names: Vec<String> = asc.attributes.attributes.keys().cloned().collect();
        for name in attr_names {
            if let Some(mut base_val) = asc.attributes.get_base(&name) {
                ui.horizontal(|ui| {
                    ui.label(&name);
                    if ui
                        .add(egui::DragValue::new(&mut base_val).speed(1.0))
                        .changed()
                    {
                        asc.attributes.set_base(&name, base_val);
                        changed = true;
                    }
                });
            }
        }
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut ui_state.new_attr_name_draft)
                    .hint_text(t("inspector.ability_system.attr_name") /* Attr name */)
                    .desired_width(90.0),
            );
            ui.add(egui::DragValue::new(&mut ui_state.new_attr_val_draft).speed(1.0));
            if ui.small_button(t("inspector.ability_system.attr") /* + Attr */).clicked() {
                let k = ui_state.new_attr_name_draft.trim().to_string();
                if !k.is_empty() {
                    asc.attributes.define(k, ui_state.new_attr_val_draft, None);
                    ui_state.new_attr_name_draft.clear();
                    changed = true;
                }
            }
        });

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.strong(t("inspector.ability_system.initial_tags") /* Initial Tags: */);
            let mut rm_idx = None;
            for (idx, t) in asc.initial_tags.iter().enumerate() {
                if ui.small_button(format!("{} ×", t.0)).clicked() {
                    rm_idx = Some(idx);
                }
            }
            if let Some(i) = rm_idx {
                asc.initial_tags.remove(i);
                changed = true;
            }
            ui.add(
                egui::TextEdit::singleline(&mut ui_state.new_gas_tag_draft)
                    .hint_text("State.Tag")
                    .desired_width(84.0),
            );
            if ui.small_button("+").clicked() {
                let t = ui_state.new_gas_tag_draft.trim().to_string();
                if !t.is_empty() {
                    asc.initial_tags.push(GameplayTag::new(t));
                    ui_state.new_gas_tag_draft.clear();
                    changed = true;
                }
            }
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.strong(tf("inspector.ability_system.granted_abilities_granted_abilities_count", &[("granted_abilities_count", &asc.granted_abilities.len())]) /* Granted Abilities ({granted_abilities_count}): */);
            if ui.small_button(t("inspector.ability_system.ability") /* + Ability */).clicked() {
                let mut idx = asc.granted_abilities.len() + 1;
                while asc
                    .granted_abilities
                    .iter()
                    .any(|s| s.def.id == format!("Ability.Custom_{idx}"))
                {
                    idx += 1;
                }
                asc.granted_abilities.push(AbilitySpec::new(AbilityDef {
                    id: format!("Ability.Custom_{idx}"),
                    script_module: Some("abilities/gravity_slam".into()),
                    input_key: Some(idx.to_string()),
                    ..Default::default()
                }));
                changed = true;
            }
        });
        let mut rm_ab = None;
        for (idx, spec) in asc.granted_abilities.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                changed |= ui.checkbox(&mut spec.enabled, "").changed();
                changed |= ui
                    .add(egui::TextEdit::singleline(&mut spec.def.id).desired_width(120.0))
                    .changed();
                let mut key_buf = spec.def.input_key.clone().unwrap_or_default();
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut key_buf)
                            .hint_text(t("inspector.ability_system.key") /* Key */)
                            .desired_width(34.0),
                    )
                    .changed()
                {
                    spec.def.input_key = if key_buf.trim().is_empty() {
                        None
                    } else {
                        Some(key_buf.trim().to_string())
                    };
                    changed = true;
                }
                if ui.small_button("×").clicked() {
                    rm_ab = Some(idx);
                }
            });
            ui.horizontal(|ui| {
                ui.weak("Luau:");
                let mut mod_buf = spec.def.script_module.clone().unwrap_or_default();
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut mod_buf)
                            .hint_text("abilities/module")
                            .desired_width(150.0),
                    )
                    .changed()
                {
                    spec.def.script_module = if mod_buf.trim().is_empty() {
                        None
                    } else {
                        Some(mod_buf.trim().to_string())
                    };
                    changed = true;
                }
            });
        }
        if let Some(i) = rm_ab {
            asc.granted_abilities.remove(i);
            changed = true;
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("ability_system", &(asc))),
                coalesce_key: Some(format!("asc:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 14. Luau Script Component ───────────────────────────

struct ScriptInspector;

impl ComponentInspector for ScriptInspector {
    fn type_id(&self) -> &'static str {
        "script"
    }
    fn title(&self) -> &'static str {
        "Luau Script"
    }
    fn icon(&self) -> &'static str {
        "📜"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("script")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("script", &(ScriptComp {
                script_path: String::new(),
                enabled: true,
                params: std::collections::BTreeMap::new(),
            }))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("script")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut sc) = bp.get_comp::<ScriptComp>("script") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut changed = false;

        ui.horizontal(|ui| {
            ui.add_enabled_ui(!is_playing, |ui| {
                changed |= ui.checkbox(&mut sc.enabled, t("common.enabled") /* Enabled */).changed();
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .small_button(t("inspector.script.hot_reload") /* 🔄 Hot Reload */)
                    .on_hover_text(t("inspector.script.reload_this_luau_script_module") /* Reload this Luau script module immediately */)
                    .clicked()
                {
                    ui_state.pending_extra_commands.push((
                        EngineCommand::ScriptReload {
                            module: Some(sc.script_path.clone()),
                        },
                        None,
                    ));
                }
            });
        });

        ui.add_enabled_ui(!is_playing, |ui| {
            ui.horizontal(|ui| {
                ui.label(t("inspector.script.module") /* Module: */);
                changed |= ui
                    .add(egui::TextEdit::singleline(&mut sc.script_path).desired_width(140.0))
                    .changed();
                if ui
                    .small_button(t("common.browse") /* Browse... */)
                    .on_hover_text(t("inspector.script.pick_luau_script_under_scripts") /* Pick a .luau script under scripts/ */)
                    .clicked()
                {
                    let mut dialog = rfd::FileDialog::new()
                        .add_filter(t("inspector.script.luau_scripts") /* Luau Scripts */, &["luau", "lua"]);
                    if std::path::Path::new("scripts").is_dir() {
                        dialog = dialog.set_directory("scripts");
                    }
                    if let Some(p) = dialog.pick_file() {
                        let norm = p.to_string_lossy().replace('\\', "/");
                        let lower = norm.to_ascii_lowercase();
                        let rel = lower
                            .find("/scripts/")
                            .map(|idx| &norm[idx + "/scripts/".len()..])
                            .unwrap_or(&norm);
                        let trimmed = rel
                            .strip_suffix(".luau")
                            .or_else(|| rel.strip_suffix(".lua"))
                            .unwrap_or(rel);
                        sc.script_path = trimmed.to_string();
                        changed = true;
                    }
                }
            });

            ui.add_space(4.0);
            ui.strong(t("inspector.script.exposed_params") /* Exposed Params: */);
            let param_keys: Vec<String> = sc.params.keys().cloned().collect();
            let mut rm_param: Option<String> = None;
            for k in param_keys {
                if let Some(val) = sc.params.get_mut(&k) {
                    ui.horizontal(|ui| {
                        ui.label(&k);
                        match val {
                            ScriptValue::Bool(b) => {
                                changed |= ui.checkbox(b, "").changed();
                            }
                            ScriptValue::Number(n) => {
                                changed |= ui.add(egui::DragValue::new(n).speed(0.1)).changed();
                            }
                            ScriptValue::String(s) => {
                                changed |= ui
                                    .add(egui::TextEdit::singleline(s).desired_width(100.0))
                                    .changed();
                            }
                            ScriptValue::Vec3(v) => {
                                changed |= drag_vec3(ui, v, 0.05);
                            }
                        }
                        if ui.small_button("×").clicked() {
                            rm_param = Some(k.clone());
                        }
                    });
                }
            }
            if let Some(rm_k) = rm_param {
                sc.params.remove(&rm_k);
                changed = true;
            }
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut ui_state.new_param_name_draft)
                        .hint_text(t("inspector.script.param") /* param */)
                        .desired_width(68.0),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut ui_state.new_param_val_draft)
                        .hint_text(t("inspector.script.val") /* val */)
                        .desired_width(64.0),
                );
                if ui.small_button(t("inspector.script.param_2") /* + Param */).clicked() {
                    let k = ui_state.new_param_name_draft.trim().to_string();
                    let raw = ui_state.new_param_val_draft.trim().to_string();
                    if !k.is_empty() {
                        let parsed = if raw.eq_ignore_ascii_case("true") {
                            ScriptValue::Bool(true)
                        } else if raw.eq_ignore_ascii_case("false") {
                            ScriptValue::Bool(false)
                        } else if let Ok(num) = raw.parse::<f64>() {
                            ScriptValue::Number(num)
                        } else {
                            ScriptValue::String(raw)
                        };
                        sc.params.insert(k, parsed);
                        ui_state.new_param_name_draft.clear();
                        ui_state.new_param_val_draft.clear();
                        changed = true;
                    }
                }
            });
        });

        if !is_playing && changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("script", &(sc))),
                coalesce_key: Some(format!("script:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 19. Skeleton ───────────────────────────

struct SkeletonInspector;

impl ComponentInspector for SkeletonInspector {
    fn type_id(&self) -> &'static str {
        "skeleton"
    }
    fn title(&self) -> &'static str {
        "Skeleton"
    }
    fn icon(&self) -> &'static str {
        "🦴"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("skeleton")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("skeleton", &(SkeletonComp {
                rig: SkeletonRig {
                    name: "NewRig".into(),
                    bones: vec![BoneDef {
                        name: "Root".into(),
                        parent: None,
                        rest_pos: [0.0; 3],
                        ..Default::default()
                    }],
                    ..Default::default()
                },
                ..Default::default()
            }))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("skeleton")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut sk) = bp.get_comp::<SkeletonComp>("skeleton") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        ui.horizontal(|ui| {
            ui.label(t("inspector.skeleton.rig") /* Rig */);
            if ui
                .add(egui::TextEdit::singleline(&mut sk.rig.name).desired_width(120.0))
                .changed()
            {
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            changed |= ui
                .checkbox(&mut sk.skinned, t("inspector.skeleton.gpu_skinned_splats") /* GPU Skinned Splats */)
                .on_hover_text(t("inspector.skeleton.enable_continuous_wgsl_linear_blend") /* Enable continuous WGSL Linear Blend Skinning pass on this entity's splats */)
                .changed();
            changed |= ui.checkbox(&mut sk.show_gizmos, t("inspector.skeleton.show_gizmos") /* Show Gizmos */).changed();
        });

        ui.weak(tf("inspector.skeleton.bones_bones_count_sockets_sockets", &[("bones_count", &sk.rig.bones.len()), ("sockets_count", &sk.rig.sockets.len()), ("weight_zones_count", &sk.rig.weight_zones.len()), ("ik_targets_count", &sk.ik_targets.len())]) /* Bones: {bones_count} | Sockets: {sockets_count} | WeightZones: {weight_zones_count} | IK: {ik_targets_count} */);

        // Bone hierarchy overview
        egui::CollapsingHeader::new(tf("inspector.skeleton.bone_hierarchy_bones_count", &[("bones_count", &sk.rig.bones.len())]) /* Bone Hierarchy ({bones_count}) */)
            .id_salt(("skel_bones", id.0))
            .default_open(false)
            .show(ui, |ui| {
                for (bi, bone) in sk.rig.bones.iter().enumerate() {
                    let parent_lbl = bone
                        .parent
                        .and_then(|pi| sk.rig.bones.get(pi))
                        .map(|pb| pb.name.as_str())
                        .unwrap_or("root");
                    let mut tags = String::new();
                    if let Some(ref bound) = bone.bound_entity_name {
                        tags.push_str(&format!(" → [{bound}]"));
                    }
                    if bone.spring.is_some() {
                        tags.push_str(t("inspector.skeleton.spring") /* 🌊Spring */);
                    }
                    ui.small(format!("#{bi} {} (← {parent_lbl}){tags}", bone.name));
                }
            });

        // Sockets summary
        if !sk.rig.sockets.is_empty() {
            egui::CollapsingHeader::new(tf("inspector.skeleton.sockets_sockets_count", &[("sockets_count", &sk.rig.sockets.len())]) /* Sockets ({sockets_count}) */)
                .id_salt(("skel_sockets", id.0))
                .default_open(false)
                .show(ui, |ui| {
                    for s in &sk.rig.sockets {
                        ui.small(format!(
                            "📌 {} → {} ({:.2}, {:.2}, {:.2})",
                            s.name, s.bone_name, s.local_pos[0], s.local_pos[1], s.local_pos[2]
                        ));
                    }
                });
        }

        // Editable IK target weights & toggles
        if !sk.ik_targets.is_empty() {
            egui::CollapsingHeader::new(tf("inspector.skeleton.two_bone_ik_ik_targets", &[("ik_targets_count", &sk.ik_targets.len())]) /* Two-Bone IK ({ik_targets_count}) */)
                .id_salt(("skel_ik", id.0))
                .default_open(false)
                .show(ui, |ui| {
                    for ik in &mut sk.ik_targets {
                        ui.horizontal(|ui| {
                            changed |= ui.checkbox(&mut ik.enabled, &ik.name).changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut ik.weight, 0.0..=1.0)
                                        .fixed_decimals(2),
                                )
                                .changed();
                        });
                        ui.horizontal(|ui| {
                            ui.weak(t("inspector.skeleton.target") /* Target */);
                            changed |= drag_vec3(ui, &mut ik.target_world, 0.03);
                        });
                    }
                });
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("skeleton", &(sk))),
                coalesce_key: Some(format!("skeleton:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 20. AnimPlayer ───────────────────────────

struct AnimPlayerInspector;

impl ComponentInspector for AnimPlayerInspector {
    fn type_id(&self) -> &'static str {
        "anim_player"
    }
    fn title(&self) -> &'static str {
        "Anim Player"
    }
    fn icon(&self) -> &'static str {
        "🎬"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("anim_player")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("anim_player", &(AnimPlayerComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("anim_player")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut ap) = bp.get_comp::<AnimPlayerComp>("anim_player") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut changed = false;

        // ── Live Play-Mode Animation Debugger ──
        if is_playing {
            if let Some(snap) = ui_state.viewport_ctx.anim_snapshot.clone() {
                egui::Frame::group(ui.style())
                    .inner_margin(egui::Margin::same(5))
                    .show(ui, |ui| {
                        ui.strong(t("inspector.anim_player.live_animation_debugger") /* 🎬 Live Animation Debugger */);
                        let frac = if snap.clip_duration.is_finite()
                            && snap.state_time.is_finite()
                            && snap.clip_duration > 1e-4
                        {
                            (snap.state_time / snap.clip_duration).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        ui.horizontal(|ui| {
                            ui.colored_label(
                                egui::Color32::from_rgb(100, 230, 150),
                                tf("inspector.anim_player.state_current_state", &[("current_state", &snap.current_state)]) /* State: {current_state} */,
                            );
                            ui.weak(format!(
                                "({} {:.2}/{:.2}s)",
                                snap.current_clip, snap.state_time, snap.clip_duration
                            ));
                        });
                        ui.add(egui::ProgressBar::new(frac).show_percentage());
                        if let Some(ref cf) = snap.crossfading_from {
                            ui.small(tf("inspector.anim_player.crossfading_cf", &[("cf", &cf)]) /* Crossfading ← {cf} */);
                        }
                        if !snap.active_layers.is_empty() {
                            for layer in &snap.active_layers {
                                ui.small(tf("inspector.anim_player.layer_name_clip_name_w", &[("name", &layer.name), ("clip_name", &layer.clip_name), ("weight", &format!("{:.2}", layer.weight)), ("time", &format!("{:.2}", layer.time))]) /* Layer '{name}': {clip_name} (w={weight}, t={time}s) */);
                            }
                        }

                        // Quick clip / state play buttons
                        if !ap.clips.is_empty() {
                            ui.horizontal_wrapped(|ui| {
                                ui.weak(t("inspector.anim_player.play") /* Play: */);
                                for clip in &ap.clips {
                                    if ui.small_button(&clip.name).clicked() {
                                        ui_state.pending_extra_commands.push((
                                            EngineCommand::AnimPlay {
                                                entity: id,
                                                clip_or_state: clip.name.clone(),
                                                crossfade: 0.10,
                                            },
                                            None,
                                        ));
                                    }
                                }
                            });
                        }

                        // Live State Machine Parameters
                        if !snap.params.is_empty() {
                            ui.separator();
                            ui.weak(t("inspector.anim_player.live_parameters") /* Live Parameters: */);
                            for (k, v) in &snap.params {
                                ui.horizontal(|ui| {
                                    match v {
                                        AnimParamValue::Float(val) => {
                                            let mut f = *val;
                                            ui.label(k);
                                            if ui
                                                .add(
                                                    egui::DragValue::new(&mut f)
                                                        .speed(0.05)
                                                        .fixed_decimals(2),
                                                )
                                                .changed()
                                            {
                                                ui_state.pending_extra_commands.push((
                                                    EngineCommand::AnimSetParam {
                                                        entity: id,
                                                        param: k.clone(),
                                                        value: AnimParamValue::Float(f),
                                                    },
                                                    Some(format!("anim_param:{}:{k}", id.0)),
                                                ));
                                            }
                                        }
                                        AnimParamValue::Bool(val) => {
                                            let mut b = *val;
                                            if ui.checkbox(&mut b, k).changed() {
                                                ui_state.pending_extra_commands.push((
                                                    EngineCommand::AnimSetParam {
                                                        entity: id,
                                                        param: k.clone(),
                                                        value: AnimParamValue::Bool(b),
                                                    },
                                                    None,
                                                ));
                                            }
                                        }
                                        AnimParamValue::Int(val) => {
                                            let mut iv = *val;
                                            ui.label(k);
                                            if ui.add(egui::DragValue::new(&mut iv).speed(1)).changed() {
                                                ui_state.pending_extra_commands.push((
                                                    EngineCommand::AnimSetParam {
                                                        entity: id,
                                                        param: k.clone(),
                                                        value: AnimParamValue::Int(iv),
                                                    },
                                                    None,
                                                ));
                                            }
                                        }
                                        AnimParamValue::Trigger(_) => {
                                            if ui
                                                .small_button(tf("inspector.anim_player.trigger_k", &[("k", &k)]) /* ⚡ Trigger {k} */)
                                                .clicked()
                                            {
                                                ui_state.pending_extra_commands.push((
                                                    EngineCommand::AnimSetParam {
                                                        entity: id,
                                                        param: k.clone(),
                                                        value: AnimParamValue::Trigger(true),
                                                    },
                                                    None,
                                                ));
                                            }
                                        }
                                    }
                                });
                            }
                        }
                    });
                ui.add_space(4.0);
            }
        }

        // ── Authoring Settings (Edit Mode) ──
        ui.add_enabled_ui(!is_playing, |ui| {
            ui.horizontal(|ui| {
                changed |= ui.checkbox(&mut ap.enabled, t("common.enabled") /* Enabled */).changed();
                changed |= ui.checkbox(&mut ap.playing, t("common.auto_play") /* Auto Play */).changed();
            });
            changed |= ui
                .add(
                    egui::Slider::new(&mut ap.speed, 0.0..=3.0)
                        .text(t("inspector.anim_player.speed") /* Speed */)
                        .fixed_decimals(2),
                )
                .changed();

            // Stepped Pixel FPS selector
            ui.horizontal_wrapped(|ui| {
                ui.label(t("inspector.anim_player.pixel_fps") /* Pixel FPS: */);
                for &(lbl, preset) in &[
                    (t("common.smooth") /* Smooth */, None),
                    ("24", Some(24.0)),
                    ("15", Some(15.0)),
                    ("12", Some(12.0)),
                    ("8", Some(8.0)),
                ] {
                    let active = match (ap.quantize_fps, preset) {
                        (None, None) => true,
                        (Some(a), Some(b)) => (a - b).abs() < 0.25,
                        _ => false,
                    };
                    if ui.selectable_label(active, lbl).clicked() && !active {
                        ap.quantize_fps = preset;
                        changed = true;
                    }
                }
            });
            changed |= ui
                .checkbox(&mut ap.smooth_root_motion, t("inspector.anim_player.smooth_root_motion") /* Smooth Root Motion */)
                .on_hover_text(t("inspector.anim_player.keep_root_translation_smooth_display") /* Keep root translation smooth at display FPS while stepping limb rotations */)
                .changed();

            // Default clip selector
            if !ap.clips.is_empty() {
                let auto_lbl = t("inspector.anim_player.auto_state_machine") /* (auto / state machine) */;
                let selected_txt = ap.default_clip.as_deref().unwrap_or(auto_lbl).to_string();
                ui.horizontal(|ui| {
                    ui.label(t("inspector.anim_player.default_clip") /* Default Clip */);
                    egui::ComboBox::from_id_salt(("anim_default_clip", id.0))
                        .selected_text(selected_txt)
                        .show_ui(ui, |ui| {
                            if ui
                                .selectable_label(ap.default_clip.is_none(), auto_lbl)
                                .clicked()
                            {
                                ap.default_clip = None;
                                changed = true;
                            }
                            for c in &ap.clips {
                                let is_cur = ap.default_clip.as_deref() == Some(c.name.as_str());
                                if ui.selectable_label(is_cur, &c.name).clicked() {
                                    ap.default_clip = Some(c.name.clone());
                                    changed = true;
                                }
                            }
                        });
                });
            }

            let sm_count = ap
                .state_machine
                .as_ref()
                .map(|sm| sm.states.len())
                .unwrap_or(0);
            ui.weak(tf("inspector.anim_player.clips_clips_count_states_sm", &[("clips_count", &ap.clips.len()), ("sm_count", &sm_count)]) /* Clips: {clips_count} | States: {sm_count} | Open Timeline tab to scrub & inspect tracks */);
        });

        if !is_playing && changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("anim_player", &(ap))),
                coalesce_key: Some(format!("anim_player:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 21. BoneSocket ───────────────────────────

struct BoneSocketInspector;

impl ComponentInspector for BoneSocketInspector {
    fn type_id(&self) -> &'static str {
        "bone_socket"
    }
    fn title(&self) -> &'static str {
        "Bone Socket"
    }
    fn icon(&self) -> &'static str {
        "📌"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("bone_socket")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("bone_socket", &(BoneSocketComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("bone_socket")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut bs) = bp.get_comp::<BoneSocketComp>("bone_socket") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        let skels = &ui_state.viewport_ctx.skeleton_entities;
        let auto_ancestor_lbl = t("inspector.bone_socket.auto_ancestor") /* (Auto Ancestor) */;
        let selected_skel_lbl = match bs.skeleton_entity {
            None => auto_ancestor_lbl.to_string(),
            Some(sid) => skels
                .iter()
                .find(|(eid, _, _)| eid.0 == sid)
                .map(|(eid, name, _)| format!("#{} {name}", eid.0))
                .unwrap_or_else(|| {
                    tf("inspector.bone_socket.sid_missing", &[("sid", &sid)]) /* #{sid} (missing) */
                }),
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.bone_socket.skeleton") /* Skeleton */);
            egui::ComboBox::from_id_salt(("bone_socket_skel", id.0))
                .selected_text(selected_skel_lbl)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(bs.skeleton_entity.is_none(), auto_ancestor_lbl)
                        .clicked()
                        && bs.skeleton_entity.is_some()
                    {
                        bs.skeleton_entity = None;
                        changed = true;
                    }
                    for (eid, name, _) in skels {
                        let is_sel = bs.skeleton_entity == Some(eid.0);
                        if ui
                            .selectable_label(is_sel, format!("#{} {name}", eid.0))
                            .clicked()
                            && !is_sel
                        {
                            bs.skeleton_entity = Some(eid.0);
                            changed = true;
                        }
                    }
                });
        });

        // Socket / Bone name edit + quick suggestions from matching skeleton
        ui.horizontal(|ui| {
            ui.label(t("inspector.bone_socket.socket") /* Socket */);
            if ui
                .add(egui::TextEdit::singleline(&mut bs.socket_name).desired_width(120.0))
                .changed()
            {
                changed = true;
            }
        });
        let suggested_targets: Option<&Vec<String>> = match bs.skeleton_entity {
            Some(sid) => skels
                .iter()
                .find(|(eid, _, _)| eid.0 == sid)
                .map(|(_, _, t)| t),
            None => ui_state
                .viewport_ctx
                .ancestor_skeleton_id
                .and_then(|aid| skels.iter().find(|(eid, _, _)| *eid == aid))
                .or_else(|| skels.first())
                .map(|(_, _, t)| t),
        };
        if let Some(targets) = suggested_targets {
            if !targets.is_empty() {
                egui::ComboBox::from_id_salt(("bone_socket_pick", id.0))
                    .selected_text(t("inspector.bone_socket.pick_socket_bone") /* Pick socket / bone... */)
                    .show_ui(ui, |ui| {
                        for t in targets {
                            if ui.selectable_label(bs.socket_name == *t, t).clicked()
                                && bs.socket_name != *t
                            {
                                bs.socket_name = t.clone();
                                changed = true;
                            }
                        }
                    });
            }
        }

        ui.horizontal(|ui| {
            ui.label(t("inspector.bone_socket.pos") /* Pos */);
            changed |= drag_vec3(ui, &mut bs.local_pos, 0.02);
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.bone_socket.rot") /* Rot */);
            changed |= drag_vec3(ui, &mut bs.local_rot_deg, 1.0);
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.bone_socket.scl") /* Scl */);
            changed |= drag_vec3(ui, &mut bs.local_scale, 0.02);
        });

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("bone_socket", &(bs))),
                coalesce_key: Some(format!("bone_socket:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 22. Terrain (Chunked 2.5D Heightfield) ───────────────────────────

struct TerrainInspector;

impl ComponentInspector for TerrainInspector {
    fn type_id(&self) -> &'static str {
        "terrain"
    }
    fn title(&self) -> &'static str {
        "Terrain"
    }
    fn icon(&self) -> &'static str {
        "🏔"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("terrain")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("terrain", &(TerrainComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("terrain")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut tc) = bp.get_comp::<TerrainComp>("terrain") else {
            return ComponentEditOut::default();
        };
        let snap = tc.inspect_snapshot();
        let mut changed = false;

        ui.small(tf("inspector.terrain.grid_grid_x_x_grid", &[("grid_x", &snap.grid_x), ("grid_z", &snap.grid_z), ("chunk_counts_0", &snap.chunk_counts[0]), ("chunk_counts_1", &snap.chunk_counts[1]), ("world_size_0", &format!("{:.2}", snap.world_size[0])), ("world_size_1", &format!("{:.2}", snap.world_size[1])), ("min_height", &format!("{:.2}", snap.min_height)), ("max_height", &format!("{:.2}", snap.max_height)), ("edited_vertex_count", &snap.edited_vertex_count), ("spline_count", &snap.spline_count)]) /* Grid: {grid_x}x{grid_z} ({chunk_counts_0}x{chunk_counts_1} chunks, {world_size_0}x{world_size_1}m) | H: [{min_height}, {max_height}] | Edits: {edited_vertex_count} | Splines: {spline_count} */);

        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut discrete_edit = false;

        ui.horizontal_wrapped(|ui| {
            if ui
                .button(t("inspector.terrain.regenerate") /* 🔄 Regenerate */)
                .on_hover_text(t("inspector.terrain.clear_manual_sculpt_deltas_regenerate") /* Clear manual sculpt deltas and regenerate from seed & generator params */)
                .clicked()
                && !is_playing
            {
                ui_state.pending_extra_commands.push((
                    EngineCommand::TerrainGenerate {
                        entity: id,
                        config: tc.config.clone(),
                    },
                    None,
                ));
            }
            if ui
                .button(t("inspector.terrain.reclassify_biomes") /* 🎨 Reclassify Biomes */)
                .on_hover_text(t("inspector.terrain.re_run_automatic_slope_elevation") /* Re-run automatic slope/elevation biome assignment over sculpted heights */)
                .clicked()
                && !is_playing
            {
                ui_state
                    .pending_extra_commands
                    .push((EngineCommand::TerrainReclassifyBiomes { entity: id }, None));
            }
            if ui.small_button(t("inspector.terrain.river") /* + River */).clicked() && !is_playing {
                let half = (snap.world_size[0] * 0.42).max(1.5);
                ui_state.pending_extra_commands.push((
                    EngineCommand::TerrainAddSpline {
                        entity: id,
                        spline: TerrainSpline {
                            name: format!("River_{}", tc.splines.len() + 1),
                            kind: TerrainSplineKind::River,
                            points_xz: vec![[-half, -half * 0.5], [0.0, 0.0], [half, half * 0.5]],
                            spline3d: None,
                            width: 1.1,
                            falloff: 0.85,
                            depth: 0.95,
                            biome_id: 5,
                            flow_speed: 2.2,
                        },
                    },
                    None,
                ));
            }
            if ui.small_button(t("inspector.terrain.road") /* + Road */).clicked() && !is_playing {
                let half = (snap.world_size[0] * 0.42).max(1.5);
                ui_state.pending_extra_commands.push((
                    EngineCommand::TerrainAddSpline {
                        entity: id,
                        spline: TerrainSpline {
                            name: format!("Road_{}", tc.splines.len() + 1),
                            kind: TerrainSplineKind::Road,
                            points_xz: vec![[-half, half * 0.4], [0.0, 0.25], [half, -half * 0.35]],
                            spline3d: None,
                            width: 0.85,
                            falloff: 0.65,
                            depth: 0.12,
                            biome_id: 1,
                            flow_speed: 0.0,
                        },
                    },
                    None,
                ));
            }
        });

        ui.separator();
        ui.horizontal(|ui| {
            ui.label(t("inspector.terrain.seed") /* Seed */);
            changed |= ui
                .add(egui::DragValue::new(&mut tc.config.seed).speed(1))
                .changed();
            ui.label(t("inspector.terrain.grid") /* Grid */);
            let draft_id = egui::Id::new(("terrain_grid_draft", id.0));
            let (mut gx, mut gz) = ui.data_mut(|d| {
                *d.get_temp_mut_or_insert_with(draft_id, || (tc.config.grid_x, tc.config.grid_z))
            });
            let resize_tip = t("inspector.terrain.release_resize_regenerate_terrain_clears") /* Release to resize & regenerate terrain (clears manual vertex deltas) */;
            let rx = ui
                .add(
                    egui::DragValue::new(&mut gx)
                        .speed(1)
                        .range(8..=192)
                        .prefix("X:"),
                )
                .on_hover_text(resize_tip);
            let rz = ui
                .add(
                    egui::DragValue::new(&mut gz)
                        .speed(1)
                        .range(8..=192)
                        .prefix("Z:"),
                )
                .on_hover_text(resize_tip);
            let active_drag_or_focus =
                rx.dragged() || rx.has_focus() || rz.dragged() || rz.has_focus();
            if !active_drag_or_focus {
                let committed = rx.drag_stopped()
                    || rx.lost_focus()
                    || rx.clicked()
                    || rz.drag_stopped()
                    || rz.lost_focus()
                    || rz.clicked();
                if committed && (gx != tc.config.grid_x || gz != tc.config.grid_z) {
                    if !is_playing {
                        let mut new_cfg = tc.config.clone();
                        new_cfg.grid_x = gx;
                        new_cfg.grid_z = gz;
                        ui_state.pending_extra_commands.push((
                            EngineCommand::TerrainGenerate {
                                entity: id,
                                config: new_cfg,
                            },
                            None,
                        ));
                    }
                } else if !rx.changed() && !rz.changed() {
                    gx = tc.config.grid_x;
                    gz = tc.config.grid_z;
                }
            }
            ui.data_mut(|d| d.insert_temp(draft_id, (gx, gz)));
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.terrain.cell") /* Cell */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut tc.config.cell_size)
                        .speed(0.01)
                        .range(0.08..=1.5),
                )
                .changed();
            ui.label(t("inspector.terrain.amp") /* Amp */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut tc.config.amplitude)
                        .speed(0.05)
                        .range(0.0..=12.0),
                )
                .changed();
            ui.label(t("inspector.terrain.freq") /* Freq */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut tc.config.frequency)
                        .speed(0.005)
                        .range(0.02..=2.0),
                )
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.terrain.ridge") /* Ridge */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut tc.config.ridge_weight)
                        .speed(0.02)
                        .range(0.0..=1.0),
                )
                .changed();
            ui.label(t("inspector.terrain.island") /* Island */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut tc.config.island_falloff)
                        .speed(0.02)
                        .range(0.0..=1.0),
                )
                .changed();
            ui.label(t("inspector.terrain.erosion") /* Erosion */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut tc.config.erosion_iterations)
                        .speed(1)
                        .range(0..=24),
                )
                .changed();
        });
        ui.horizontal(|ui| {
            let mut has_terrace = tc.config.terrace_steps.is_some();
            if ui.checkbox(&mut has_terrace, t("inspector.terrain.terraces") /* Terraces */).changed() {
                tc.config.terrace_steps = if has_terrace { Some(6) } else { None };
                changed = true;
            }
            if let Some(ref mut steps) = tc.config.terrace_steps {
                changed |= ui
                    .add(egui::DragValue::new(steps).speed(1).range(2..=24))
                    .changed();
            }
            let mut has_water = tc.config.water_level.is_some();
            if ui.checkbox(&mut has_water, t("inspector.terrain.water") /* Water */).changed() {
                tc.config.water_level = if has_water { Some(-0.2) } else { None };
                changed = true;
            }
            if let Some(ref mut wl) = tc.config.water_level {
                changed |= ui
                    .add(egui::DragValue::new(wl).speed(0.02).range(-8.0..=8.0))
                    .changed();
            }
        });
        ui.horizontal(|ui| {
            changed |= ui
                .checkbox(&mut tc.config.contour_enabled, t("inspector.terrain.contour_ribbon") /* Contour Ribbon */)
                .changed();
            if tc.config.contour_enabled {
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut tc.config.contour_step)
                            .speed(0.02)
                            .range(0.1..=4.0)
                            .prefix("ΔY:"),
                    )
                    .changed();
            }
            changed |= ui
                .checkbox(&mut tc.config.cliff_fill_enabled, t("inspector.terrain.cliff_fill") /* Cliff Fill */)
                .changed();
        });
        ui.horizontal(|ui| {
            changed |= ui
                .checkbox(&mut tc.config.scatter_enabled, t("inspector.terrain.scatter") /* Scatter */)
                .changed();
            if tc.config.scatter_enabled {
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut tc.config.scatter_density)
                            .speed(0.05)
                            .range(0.0..=2.5)
                            .prefix(t("inspector.terrain.dens") /* Dens: */),
                    )
                    .changed();
            }
            ui.label(t("inspector.terrain.splat") /* Splat× */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut tc.config.splat_scale)
                        .speed(0.02)
                        .range(0.4..=2.0),
                )
                .changed();
        });

        egui::CollapsingHeader::new(tf("inspector.terrain.interactive_trails_active_active_trail", &[("active_trail_count", &snap.active_trail_count)]) /* Interactive Trails (active={active_trail_count}) */)
            .id_salt(("terrain_trails", id.0))
            .default_open(false)
            .show(ui, |ui| {
                changed |= ui
                    .checkbox(&mut tc.trails_config.enabled, t("inspector.terrain.enable_gpu_terraintrails") /* Enable GPU TerrainTrails */)
                    .changed();
                ui.horizontal(|ui| {
                    ui.label(t("inspector.terrain.decay_s") /* Decay(s) */);
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut tc.trails_config.decay_seconds)
                                .speed(0.2)
                                .range(0.5..=30.0),
                        )
                        .changed();
                    ui.label(t("inspector.terrain.ripplespd") /* RippleSpd */);
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut tc.trails_config.ripple_speed)
                                .speed(0.05)
                                .range(0.2..=8.0),
                        )
                        .changed();
                });
            });

        egui::CollapsingHeader::new(tf("inspector.terrain.biomes_biomes_count", &[("biomes_count", &tc.biomes.len())]) /* Biomes ({biomes_count}) */)
            .id_salt(("terrain_biomes", id.0))
            .default_open(false)
            .show(ui, |ui| {
                for (i, b) in tc.biomes.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        ui.small(format!("{i}:"));
                        changed |= ui.color_edit_button_srgb(&mut b.color).changed();
                        ui.label(&b.name);
                        ui.weak(format!("[{:?} / {:?}]", b.footprint, b.trail_reaction));
                    });
                }
            });

        if !tc.splines.is_empty() {
            egui::CollapsingHeader::new(tf("inspector.terrain.splines_splines_count", &[("splines_count", &tc.splines.len())]) /* Splines ({splines_count}) */)
                .id_salt(("terrain_splines", id.0))
                .default_open(false)
                .show(ui, |ui| {
                    let mut remove_idx = None;
                    for (i, sp) in tc.splines.iter().enumerate() {
                        ui.horizontal(|ui| {
                            ui.label(format!(
                                "{:?} '{}' (w={:.2}, d={:.2}, {} pts)",
                                sp.kind,
                                sp.name,
                                sp.width,
                                sp.depth,
                                sp.points_xz.len()
                            ));
                            if ui.small_button("✖").clicked() {
                                remove_idx = Some(i);
                            }
                        });
                    }
                    if let Some(ri) = remove_idx {
                        tc.splines.remove(ri);
                        changed = true;
                        discrete_edit = true;
                    }
                });
        }

        if changed {
            tc.reset_runtime_state();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("terrain", &(tc))),
                coalesce_key: if discrete_edit {
                    None
                } else {
                    Some(format!("terrain:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 23. PCG World (Procedural Recipe Compiler) ───────────────────────────

struct PcgWorldInspector;

impl ComponentInspector for PcgWorldInspector {
    fn type_id(&self) -> &'static str {
        "pcg_world"
    }
    fn title(&self) -> &'static str {
        "PCG World"
    }
    fn icon(&self) -> &'static str {
        "🌍"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("pcg_world")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("pcg_world", &(PcgWorldComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("pcg_world")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut pcg) = bp.get_comp::<PcgWorldComp>("pcg_world") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut changed = false;
        let mut discrete_edit = false;

        // Recipe Name (commit on focus loss / Enter)
        ui.horizontal(|ui| {
            ui.label(t("inspector.pcg_world.recipe") /* Recipe: */);
            let name_id = ui.make_persistent_id(("pcg_recipe_name", id.0));
            if !ui.memory(|m| m.has_focus(name_id))
                && ui_state.pcg_recipe_name_draft != pcg.recipe.name
            {
                ui_state.pcg_recipe_name_draft = pcg.recipe.name.clone();
            }
            let resp = ui.add(
                egui::TextEdit::singleline(&mut ui_state.pcg_recipe_name_draft)
                    .id(name_id)
                    .desired_width(150.0),
            );
            if (resp.lost_focus() || ui.input(|i| i.key_pressed(egui::Key::Enter)))
                && !ui_state.pcg_recipe_name_draft.trim().is_empty()
                && ui_state.pcg_recipe_name_draft.trim() != pcg.recipe.name
            {
                pcg.recipe.name = ui_state.pcg_recipe_name_draft.trim().to_string();
                changed = true;
                discrete_edit = true;
            }
        });

        // Seed + Zone coordinate controls
        ui.horizontal(|ui| {
            ui.label(t("common.seed") /* Seed: */);
            changed |= ui
                .add(egui::DragValue::new(&mut pcg.recipe.seed).speed(1))
                .changed();
            ui.label(t("inspector.pcg_world.zone") /* Zone: */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut pcg.recipe.zone.qx)
                        .speed(1)
                        .range(-4096..=4096)
                        .prefix("X:"),
                )
                .changed();
            changed |= ui
                .add(
                    egui::DragValue::new(&mut pcg.recipe.zone.qz)
                        .speed(1)
                        .range(-4096..=4096)
                        .prefix("Z:"),
                )
                .changed();
        });

        // Climate / Biome / Grammar summary counts
        let climate_nodes = pcg
            .recipe
            .nodes
            .iter()
            .filter(|n| matches!(n, PcgNode::ClimateAndBiomes { .. }))
            .count();
        let grammar_rules: usize = pcg
            .recipe
            .nodes
            .iter()
            .map(|n| match n {
                PcgNode::LandmarkGrammar { rules } => rules.len(),
                _ => 0,
            })
            .sum();
        let biome_count = default_whittaker_palette().len();
        let river_nodes = pcg
            .recipe
            .nodes
            .iter()
            .filter(|n| matches!(n, PcgNode::WatershedRiver { .. }))
            .count();

        ui.small(tf("inspector.pcg_world.grid_grid_x_x_grid", &[("grid_x", &pcg.recipe.grid_x), ("grid_z", &pcg.recipe.grid_z), ("cell_size", &format!("{:.2}", pcg.recipe.cell_size)), ("nodes_count", &pcg.recipe.nodes.len()), ("climate_nodes", &climate_nodes), ("biome_count", &biome_count), ("river_nodes", &river_nodes), ("grammar_rules", &grammar_rules)]) /* Grid: {grid_x}x{grid_z} ({cell_size}m) | Nodes: {nodes_count} | Climate: {climate_nodes} | Biomes: {biome_count} | Rivers: {river_nodes} | Rules: {grammar_rules} */);
        if pcg.last_compiled_hash != 0 {
            ui.weak(tf("inspector.pcg_world.compiled_hash_0x_last_compiled", &[("last_compiled_hash", &format!("{:016X}", pcg.last_compiled_hash))]) /* Compiled Hash: 0x{last_compiled_hash} */);
        }

        ui.horizontal(|ui| {
            if ui
                .checkbox(&mut pcg.auto_compile_on_load, t("inspector.pcg_world.auto_compile_on_load") /* Auto-Compile on Load */)
                .changed()
            {
                changed = true;
                discrete_edit = true;
            }
        });

        ui.horizontal_wrapped(|ui| {
            if ui
                .button(t("inspector.pcg_world.recompile_world") /* 🌍 Recompile World */)
                .on_hover_text(t("inspector.pcg_world.deterministically_compile_this_pcg_recipe") /* Deterministically compile this PCG recipe into Terrain, Chemistry Field, and Destructible Landmarks */)
                .clicked()
                && !is_playing
            {
                ui_state.pending_extra_commands.push((
                    EngineCommand::PcgCompileWorld {
                        recipe: pcg.recipe.sanitized(),
                        seed_chemistry: true,
                        replace_world: true,
                    },
                    None,
                ));
            }
            if ui
                .small_button(t("inspector.pcg_world.additive_compile") /* + Additive Compile */)
                .on_hover_text(t("inspector.pcg_world.compile_recipe_into_existing_scene") /* Compile recipe into the existing scene without clearing other entities */)
                .clicked()
                && !is_playing
            {
                ui_state.pending_extra_commands.push((
                    EngineCommand::PcgCompileWorld {
                        recipe: pcg.recipe.sanitized(),
                        seed_chemistry: true,
                        replace_world: false,
                    },
                    None,
                ));
            }
        });

        if changed {
            pcg.recipe = pcg.recipe.sanitized();
            pcg.reset_runtime_state();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("pcg_world", &(pcg))),
                coalesce_key: if discrete_edit {
                    None
                } else {
                    Some(format!("pcg_world:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 24. Environment Field (Elemental Chemistry) ───────────────────────────

struct EnvironmentFieldInspector;

impl ComponentInspector for EnvironmentFieldInspector {
    fn type_id(&self) -> &'static str {
        "environment_field"
    }
    fn title(&self) -> &'static str {
        "Environment Field"
    }
    fn icon(&self) -> &'static str {
        "🔥"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("environment_field")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("environment_field", &(EnvironmentFieldComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("environment_field")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut ef) = bp.get_comp::<EnvironmentFieldComp>("environment_field") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let snap = ui_state
            .viewport_ctx
            .chem_snapshot
            .clone()
            .unwrap_or_else(|| ef.inspect_snapshot());

        let mut changed = false;
        let mut discrete_edit = false;

        // Grid dimensions & temperature stats
        ui.small(tf("inspector.environment_field.grid_grid_x_x_grid", &[("grid_x", &snap.grid_x), ("grid_z", &snap.grid_z), ("cell_size", &format!("{:.2}", snap.cell_size)), ("world_size_0", &format!("{:.1}", snap.world_size[0])), ("world_size_1", &format!("{:.1}", snap.world_size[1])), ("step_count", &snap.step_count), ("sparse_override_coun", &snap.sparse_override_count)]) /* Grid: {grid_x}x{grid_z} ({cell_size}m cell, {world_size_0}x{world_size_1}m) | Steps: {step_count} | Overrides: {sparse_override_coun} */);
        ui.small(tf("inspector.environment_field.temp_min_temp_c_c", &[("min_temp_c", &format!("{:.1}", snap.min_temp_c)), ("max_temp_c", &format!("{:.1}", snap.max_temp_c)), ("avg_temp_c", &format!("{:.1}", snap.avg_temp_c)), ("max_updraft_y", &format!("{:.2}", snap.max_updraft_y))]) /* Temp: [{min_temp_c}°C, {max_temp_c}°C] (avg {avg_temp_c}°C) | Max Updraft: {max_updraft_y} */);

        // Active elemental cell counters
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                element_ring_color(ElementKind::Fire),
                tf("inspector.environment_field.burn_active_burn_cells", &[("active_burn_cells", &snap.active_burn_cells)]) /* 🔥 Burn: {active_burn_cells} */,
            );
            ui.colored_label(
                egui::Color32::from_rgb(175, 170, 175),
                tf("inspector.environment_field.char_charred_cells", &[("charred_cells", &snap.charred_cells)]) /* ⬛ Char: {charred_cells} */,
            );
            ui.colored_label(
                element_ring_color(ElementKind::Water),
                tf("inspector.environment_field.wet_wet_cells", &[("wet_cells", &snap.wet_cells)]) /* 💧 Wet: {wet_cells} */,
            );
            ui.colored_label(
                element_ring_color(ElementKind::Frost),
                tf("inspector.environment_field.frost_frozen_cells", &[("frozen_cells", &snap.frozen_cells)]) /* ❄ Frost: {frozen_cells} */,
            );
            ui.colored_label(
                element_ring_color(ElementKind::Electricity),
                tf("inspector.environment_field.charge_charged_cells", &[("charged_cells", &snap.charged_cells)]) /* ⚡ Charge: {charged_cells} */,
            );
            ui.colored_label(
                element_ring_color(ElementKind::Oil),
                tf("inspector.environment_field.oil_oil_cells", &[("oil_cells", &snap.oil_cells)]) /* 🛢 Oil: {oil_cells} */,
            );
        });

        ui.separator();

        // Edit-mode configuration (Enable toggle + Wind XZ sliders)
        ui.add_enabled_ui(!is_playing, |ui| {
            ui.horizontal(|ui| {
                if ui.checkbox(&mut ef.enabled, t("common.enabled") /* Enabled */).changed() {
                    changed = true;
                    discrete_edit = true;
                }
                if ui
                    .checkbox(&mut ef.seed_from_scene_terrain, t("inspector.environment_field.seed_from_terrain") /* Seed from Terrain */)
                    .changed()
                {
                    changed = true;
                    discrete_edit = true;
                }
            });

            changed |= ui
                .add(
                    egui::Slider::new(&mut ef.config.base_wind_xz[0], -10.0..=10.0)
                        .text(t("inspector.environment_field.wind_x") /* Wind X */)
                        .clamping(egui::SliderClamping::Always),
                )
                .changed();
            changed |= ui
                .add(
                    egui::Slider::new(&mut ef.config.base_wind_xz[1], -10.0..=10.0)
                        .text(t("inspector.environment_field.wind_z") /* Wind Z */)
                        .clamping(egui::SliderClamping::Always),
                )
                .changed();

            egui::CollapsingHeader::new(t("inspector.environment_field.field_dimensions_rates") /* Field Dimensions & Rates */)
                .id_salt(("env_field_rates", id.0))
                .default_open(false)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.environment_field.grid") /* Grid: */);
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut ef.config.grid_x)
                                    .speed(1)
                                    .range(8..=256)
                                    .prefix("X:"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut ef.config.grid_z)
                                    .speed(1)
                                    .range(8..=256)
                                    .prefix("Z:"),
                            )
                            .changed();
                        changed |= ui
                            .add(
                                egui::DragValue::new(&mut ef.config.cell_size)
                                    .speed(0.01)
                                    .range(0.08..=2.0)
                                    .prefix(t("inspector.environment_field.cell") /* Cell: */),
                            )
                            .changed();
                    });
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut ef.config.fire_spread_rate, 0.0..=4.0)
                                .text(t("inspector.environment_field.fire_spread") /* Fire Spread */),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut ef.config.wind_advection, 0.0..=2.5)
                                .text(t("inspector.environment_field.wind_advect") /* Wind Advect */),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut ef.config.cooling_rate, 0.02..=2.0)
                                .text(t("inspector.environment_field.cooling") /* Cooling */),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut ef.config.ecology_regrowth_rate, 0.0..=0.5)
                                .text(t("inspector.environment_field.regrowth") /* Regrowth */),
                        )
                        .changed();
                });
        });

        ui.separator();

        // Live Simulation & Quick Element Test Inject (works in BOTH Edit and Play mode!)
        let edit_persistent = !is_playing;
        let center_xz = world_pos
            .filter(|p| p.is_finite())
            .map(|p| [p.x, p.z])
            .unwrap_or([0.0, 0.0]);

        ui.horizontal_wrapped(|ui| {
            if ui
                .button(t("inspector.environment_field.step_10_ticks") /* ⏭ Step 10 Ticks */)
                .on_hover_text(t("inspector.environment_field.advance_cellular_chemistry_simulation_10") /* Advance cellular chemistry simulation by 10 ticks */)
                .clicked()
            {
                ui_state.pending_extra_commands.push((
                    EngineCommand::ChemistryStep {
                        steps: 10,
                        dt: None,
                        edit_persistent,
                    },
                    None,
                ));
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.small(t("inspector.environment_field.quick_inject") /* Quick Inject: */);
            for el in CHEM_BRUSH_ELEMENTS {
                if ui
                    .small_button(
                        egui::RichText::new(element_label(el)).color(element_ring_color(el)),
                    )
                    .on_hover_text({
                        let cx = center_xz[0];
                        let cz = center_xz[1];
                        tf("inspector.environment_field.test_inject_el_cx_cz", &[("el", &format!("{:?}", el)), ("cx", &format!("{:.1}", cx)), ("cz", &format!("{:.1}", cz))]) /* Test-inject {el} at ({cx}, {cz}) radius=1.5 */
                    })
                    .clicked()
                {
                    ui_state.pending_extra_commands.push((
                        EngineCommand::ChemistryInject {
                            entity: Some(id),
                            pos_xz: center_xz,
                            radius: 1.5,
                            element: el,
                            strength: 1.2,
                            edit_persistent,
                        },
                        None,
                    ));
                }
            }
        });

        if !is_playing && changed {
            ef.config = ef.config.sanitized();
            ef.reset_runtime_state();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("environment_field", &(ef))),
                coalesce_key: if discrete_edit {
                    None
                } else {
                    Some(format!("env_field:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 25. Destructible Voxel (Teardown-Style Fracture) ───────────────────────────

struct DestructibleVoxelInspector;

fn voxel_recipe_kind_label(recipe: &VoxelRecipe) -> &'static str {
    match recipe {
        VoxelRecipe::Watchtower { .. } => "Watchtower",
        VoxelRecipe::WoodenBridge { .. } => "WoodenBridge",
        VoxelRecipe::StoneWall { .. } => "StoneWall",
        VoxelRecipe::CrateStack { .. } => "CrateStack",
        VoxelRecipe::OilBarrel { .. } => "OilBarrel",
        VoxelRecipe::FromSdf { .. } => "FromSdf",
        VoxelRecipe::Custom { .. } => "Custom",
        VoxelRecipe::SparseCompressed { .. } => "Custom (Compressed)",
        VoxelRecipe::AssetRef { .. } => "Vox Asset",
    }
}

fn footprint_label(fp: FootprintShape) -> &'static str {
    footprint_shape_label(fp)
}

fn anchor_policy_label(policy: &AnchorPolicy) -> &'static str {
    match policy {
        AnchorPolicy::BottomLayer => "BottomLayer",
        AnchorPolicy::NoneFreeFloating => "NoneFreeFloating",
        AnchorPolicy::ExplicitCoords { .. } => "ExplicitCoords",
    }
}

impl ComponentInspector for DestructibleVoxelInspector {
    fn type_id(&self) -> &'static str {
        "destructible_voxel"
    }
    fn title(&self) -> &'static str {
        "Destructible Voxel"
    }
    fn icon(&self) -> &'static str {
        "🧱"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("destructible_voxel")
    }
    fn add_default(&self, _bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        let mut comp = DestructibleVoxelComp::default();
        comp.outline_group_id = next_kind_id;
        EntityPatch::default().with_set("destructible_voxel", &(comp))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("destructible_voxel")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut dv) = bp.get_comp::<DestructibleVoxelComp>("destructible_voxel") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let snap = ui_state
            .viewport_ctx
            .destruct_snapshot
            .clone()
            .unwrap_or_else(|| dv.inspect_snapshot());

        let mut changed = false;
        let mut discrete_edit = false;

        // Recipe selector & dimensions
        let cur_recipe = voxel_recipe_kind_label(&dv.recipe);
        let recipe_choices: &[(&str, &str)] = &[
            ("Watchtower", t("inspector.destructible_voxel.watchtower") /* Watchtower */),
            ("WoodenBridge", t("inspector.destructible_voxel.woodenbridge") /* WoodenBridge */),
            ("StoneWall", t("inspector.destructible_voxel.stonewall") /* StoneWall */),
            ("CrateStack", t("inspector.destructible_voxel.cratestack") /* CrateStack */),
            ("OilBarrel", t("inspector.destructible_voxel.oilbarrel") /* OilBarrel */),
            ("Custom (Compressed)", t("inspector.destructible_voxel.custom_compressed") /* Custom (Compressed) */),
            ("Vox Asset", t("inspector.destructible_voxel.vox_asset") /* Vox Asset */),
        ];
        let cur_recipe_disp = recipe_choices
            .iter()
            .find(|(k, _)| *k == cur_recipe)
            .map(|(_, d)| *d)
            .unwrap_or(cur_recipe);
        ui.horizontal(|ui| {
            ui.label(t("inspector.destructible_voxel.recipe") /* Recipe: */);
            egui::ComboBox::from_id_salt(("destruct_recipe_combo", id.0))
                .selected_text(cur_recipe_disp)
                .width(135.0)
                .show_ui(ui, |ui| {
                    for &(name, disp) in recipe_choices {
                        if ui.selectable_label(cur_recipe == name, disp).clicked()
                            && cur_recipe != name
                        {
                            dv.recipe = match name {
                                "Watchtower" => VoxelRecipe::Watchtower {
                                    width: 10,
                                    height: 16,
                                    depth: 10,
                                },
                                "WoodenBridge" => VoxelRecipe::WoodenBridge {
                                    length: 18,
                                    width: 4,
                                    thickness: 2,
                                    pillar_height: 4,
                                },
                                "StoneWall" => VoxelRecipe::StoneWall {
                                    width: 14,
                                    height: 8,
                                    depth: 3,
                                    arch_opening: true,
                                },
                                "CrateStack" => VoxelRecipe::CrateStack {
                                    width: 6,
                                    height: 6,
                                    depth: 6,
                                },
                                "OilBarrel" => VoxelRecipe::OilBarrel {
                                    radius_vox: 2,
                                    height: 6,
                                },
                                "Custom (Compressed)" => {
                                    let mut vol = VoxelVolume::new_empty(
                                        [8, 8, 8],
                                        dv.voxel_size,
                                        dv.anchor_policy.clone(),
                                    );
                                    vol.sculpt_box_fill(
                                        [2, 0, 2],
                                        [5, 3, 5],
                                        VoxelMaterialKind::Stone,
                                    );
                                    VoxelRecipe::from_volume_compressed(&vol)
                                }
                                _ => VoxelRecipe::AssetRef {
                                    uri: String::new(),
                                    max_dim: MAX_VOLUME_DIM,
                                    preserve_palette: true,
                                },
                            };
                            dv.sparse_overrides.clear();
                            changed = true;
                            discrete_edit = true;
                        }
                    }
                });
            ui.weak(format!(
                "{}x{}x{}",
                snap.dims[0], snap.dims[1], snap.dims[2]
            ));
        });

        // External AssetRef controls (URI, Preserve Palette, Reload, Bake Inline)
        if let VoxelRecipe::AssetRef {
            ref mut uri,
            ref mut preserve_palette,
            ..
        } = dv.recipe
        {
            ui.horizontal(|ui| {
                ui.label(t("inspector.destructible_voxel.asset_uri") /* Asset URI: */);
                if ui
                    .add_enabled(!is_playing, egui::TextEdit::singleline(uri).desired_width(155.0))
                    .changed()
                {
                    changed = true;
                }
                if ui
                    .add_enabled(!is_playing, egui::Button::new("..."))
                    .on_hover_text(t("inspector.destructible_voxel.pick_external_magicavoxel_vox_file") /* Pick an external MagicaVoxel .vox file to link */)
                    .clicked()
                {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter("MagicaVoxel (.vox)", &["vox"])
                        .pick_file()
                    {
                        *uri = p.to_string_lossy().replace('\\', "/");
                        changed = true;
                        discrete_edit = true;
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        !is_playing,
                        egui::Checkbox::new(preserve_palette, t("inspector.destructible_voxel.preserve_palette") /* Preserve Palette */),
                    )
                    .changed()
                {
                    changed = true;
                    discrete_edit = true;
                }
                if ui
                    .add_enabled(
                        !is_playing && !uri.trim().is_empty(),
                        egui::Button::new(t("inspector.destructible_voxel.reload_asset") /* 🔄 Reload Asset */),
                    )
                    .on_hover_text(t("inspector.destructible_voxel.re_read_external_vox_from") /* Re-read external .vox from disk while keeping entity palette & damage overrides */)
                    .clicked()
                {
                    ui_state.pending_reload_destruct_asset = Some(id);
                }
                if ui
                    .add_enabled(
                        !is_playing && !uri.trim().is_empty(),
                        egui::Button::new(t("inspector.destructible_voxel.bake_inline") /* 📦 Bake Inline */),
                    )
                    .on_hover_text(t("inspector.destructible_voxel.snapshot_external_vox_palette_into") /* Snapshot external .vox & palette into self-contained compressed inline voxels (Undoable) */)
                    .clicked()
                {
                    ui_state.pending_bake_destruct_inline = Some(id);
                }
            });
            ui.separator();
        }

        // Solid voxel stats & Structural Integrity progress bar (0%..100%)
        ui.small(tf("inspector.destructible_voxel.solid_voxels_current_solid_count", &[("current_solid_count", &snap.current_solid_count), ("initial_solid_count", &snap.initial_solid_count), ("total_mass", &format!("{:.1}", snap.total_mass)), ("generation", &snap.generation), ("override_count", &snap.override_count), ("custom_material_coun", &snap.custom_material_count)]) /* Solid Voxels: {current_solid_count} / {initial_solid_count} | Mass: {total_mass} | Gen: {generation} | Overrides: {override_count} | Palette: {custom_material_coun} */);

        let integrity = if snap.integrity.is_finite() {
            snap.integrity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bar_color = if integrity > 0.65 {
            egui::Color32::from_rgb(80, 210, 120)
        } else if integrity > 0.30 {
            egui::Color32::from_rgb(245, 185, 65)
        } else {
            egui::Color32::from_rgb(235, 80, 75)
        };
        ui.add(
            egui::ProgressBar::new(integrity)
                .text(tf("inspector.destructible_voxel.structural_integrity_integrity", &[("integrity", &format!("{:.0}", integrity * 100.0))]) /* Structural Integrity: {integrity}% */)
                .fill(bar_color),
        );

        ui.separator();

        // Voxel size
        changed |= ui
            .add(
                egui::Slider::new(&mut dv.voxel_size, 0.04..=1.0)
                    .text(t("inspector.destructible_voxel.voxel_size") /* Voxel Size */)
                    .clamping(egui::SliderClamping::Always),
            )
            .changed();

        // Anchor Policy selector
        let cur_anchor = anchor_policy_label(&dv.anchor_policy);
        let anchor_disp = match cur_anchor {
            "BottomLayer" => t("inspector.destructible_voxel.bottomlayer") /* BottomLayer */,
            "NoneFreeFloating" => t("inspector.destructible_voxel.nonefreefloating") /* NoneFreeFloating */,
            _ => t("inspector.destructible_voxel.explicitcoords") /* ExplicitCoords */,
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.destructible_voxel.anchor_policy") /* Anchor Policy: */);
            egui::ComboBox::from_id_salt(("destruct_anchor_combo", id.0))
                .selected_text(anchor_disp)
                .width(145.0)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(
                            cur_anchor == "BottomLayer",
                            t("inspector.destructible_voxel.bottomlayer") /* BottomLayer */,
                        )
                        .clicked()
                        && cur_anchor != "BottomLayer"
                    {
                        dv.anchor_policy = AnchorPolicy::BottomLayer;
                        changed = true;
                        discrete_edit = true;
                    }
                    if ui
                        .selectable_label(
                            cur_anchor == "NoneFreeFloating",
                            t("inspector.destructible_voxel.nonefreefloating") /* NoneFreeFloating */,
                        )
                        .clicked()
                        && cur_anchor != "NoneFreeFloating"
                    {
                        dv.anchor_policy = AnchorPolicy::NoneFreeFloating;
                        changed = true;
                        discrete_edit = true;
                    }
                    if ui
                        .selectable_label(
                            cur_anchor == "ExplicitCoords",
                            t("inspector.destructible_voxel.explicitcoords") /* ExplicitCoords */,
                        )
                        .clicked()
                        && cur_anchor != "ExplicitCoords"
                    {
                        dv.anchor_policy = AnchorPolicy::ExplicitCoords {
                            coords: vec![[0, 0, 0]],
                        };
                        changed = true;
                        discrete_edit = true;
                    }
                });
        });

        // Micro-debris threshold
        let mut micro = dv.micro_debris_threshold.min(64) as u32;
        if ui
            .add(egui::Slider::new(&mut micro, 0..=64).text(t("inspector.destructible_voxel.micro_debris_thresh") /* Micro-Debris Thresh */))
            .changed()
        {
            dv.micro_debris_threshold = micro as usize;
            changed = true;
        }

        // ── Custom Material Palette Editor (Slots 1..=255) ──
        let eff_palette = ui_state
            .viewport_ctx
            .destruct_effective_palette
            .clone()
            .unwrap_or_else(|| dv.effective_palette());

        let mut visible_slots: std::collections::BTreeSet<u8> = std::collections::BTreeSet::new();
        for &sid in &snap.used_material_ids {
            if sid != 0 {
                visible_slots.insert(sid);
            }
        }
        for &sid in eff_palette.entries.keys() {
            if sid != 0 {
                visible_slots.insert(sid);
            }
        }
        for &sid in dv.palette.entries.keys() {
            if sid != 0 {
                visible_slots.insert(sid);
            }
        }
        if visible_slots.is_empty() {
            for sid in 1u8..=7 {
                visible_slots.insert(sid);
            }
        }

        egui::CollapsingHeader::new(tf("inspector.destructible_voxel.material_palette_visible_slots_count", &[("visible_slots_count", &visible_slots.len()), ("palette_count", &dv.palette.len())]) /* 🎨 Material Palette ({visible_slots_count} slots, {palette_count} custom) */)
        .id_salt(("destruct_palette_hdr", id.0))
        .default_open(!dv.palette.is_empty())
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                for &sid in &visible_slots {
                    let def = eff_palette.resolve(sid);
                    let is_override = dv.palette.get(sid).is_some();
                    let selected = ui_state.destruct_selected_slot == sid;
                    let swatch = egui::Color32::from_rgb(def.color[0], def.color[1], def.color[2]);
                    let label_txt = if is_override {
                        format!("#{sid}*")
                    } else {
                        format!("#{sid}")
                    };
                    let btn = egui::Button::new(
                        egui::RichText::new(label_txt)
                            .small()
                            .color(if (def.color[0] as u32 * 3 + def.color[1] as u32 * 6 + def.color[2] as u32) > 1280 {
                                egui::Color32::BLACK
                            } else {
                                egui::Color32::WHITE
                            }),
                    )
                    .fill(swatch)
                    .stroke(if selected {
                        egui::Stroke::new(2.0, egui::Color32::YELLOW)
                    } else {
                        egui::Stroke::new(1.0, egui::Color32::from_gray(70))
                    });
                    if ui
                        .add(btn)
                        .on_hover_text(tf("inspector.destructible_voxel.slot_sid_name_base_kind", &[("sid", &sid), ("name", &def.name), ("base_kind", &format!("{:?}", def.base_kind)), ("hardness", &format!("{:.2}", def.hardness)), ("density", &format!("{:.2}", def.density)), ("flammability", &format!("{:.2}", def.flammability))]) /* Slot #{sid}: {name} ({base_kind})\nHardness: {hardness} | Density: {density} | Flamm: {flammability} */)
                        .clicked()
                    {
                        ui_state.destruct_selected_slot = sid;
                    }
                }
                if ui
                    .add_enabled(!is_playing, egui::Button::new(t("inspector.destructible_voxel.custom") /* + Custom */))
                    .on_hover_text(t("inspector.destructible_voxel.allocate_new_custom_material_slot") /* Allocate a new custom material slot (8..=255) */)
                    .clicked()
                {
                    let mut next_slot = None;
                    for candidate in engine_destruct::FIRST_CUSTOM_SLOT..=u8::MAX {
                        if eff_palette.get(candidate).is_none()
                            && dv.palette.get(candidate).is_none()
                        {
                            next_slot = Some(candidate);
                            break;
                        }
                    }
                    if let Some(slot) = next_slot {
                        let def = VoxelMaterialDef::from_rgb_and_kind(
                            format!("Custom #{slot}"),
                            [180, 140, 220],
                            VoxelMaterialKind::Stone,
                        );
                        dv.palette.set(slot, def);
                        ui_state.destruct_selected_slot = slot;
                        changed = true;
                        discrete_edit = true;
                    }
                }
            });

            if ui_state.destruct_selected_slot == 0
                || !visible_slots.contains(&ui_state.destruct_selected_slot)
            {
                if let Some(&first) = visible_slots.iter().next() {
                    ui_state.destruct_selected_slot = first;
                }
            }

            let sel_slot = ui_state.destruct_selected_slot;
            if sel_slot != 0 {
                ui.separator();
                let mut def = dv
                    .palette
                    .get(sel_slot)
                    .cloned()
                    .unwrap_or_else(|| eff_palette.resolve(sel_slot));
                let mut slot_changed = false;
                let mut slot_discrete = false;

                ui.horizontal(|ui| {
                    ui.strong(tf("inspector.destructible_voxel.slot_sel_slot", &[("sel_slot", &sel_slot)]) /* Slot #{sel_slot} */);
                    if dv.palette.get(sel_slot).is_some()
                        && ui
                            .add_enabled(!is_playing, egui::Button::new(t("inspector.destructible_voxel.reset_slot") /* Reset Slot */).small())
                            .on_hover_text(t("inspector.destructible_voxel.remove_entity_level_override_this") /* Remove entity-level override for this slot */)
                            .clicked()
                    {
                        dv.palette.remove(sel_slot);
                        changed = true;
                        discrete_edit = true;
                    }
                });

                ui.add_enabled_ui(!is_playing, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.destructible_voxel.name") /* Name: */);
                        if ui
                            .add(egui::TextEdit::singleline(&mut def.name).desired_width(130.0))
                            .changed()
                        {
                            slot_changed = true;
                        }
                    });
                    let vox_mat_label = |k: VoxelMaterialKind| -> &'static str {
                        match k {
                            VoxelMaterialKind::Empty => t("inspector.destructible_voxel.empty") /* Empty */,
                            VoxelMaterialKind::Stone => t("inspector.destructible_voxel.stone") /* Stone */,
                            VoxelMaterialKind::Wood => t("inspector.destructible_voxel.wood") /* Wood */,
                            VoxelMaterialKind::Brick => t("inspector.destructible_voxel.brick") /* Brick */,
                            VoxelMaterialKind::Metal => t("inspector.destructible_voxel.metal") /* Metal */,
                            VoxelMaterialKind::Ice => t("inspector.destructible_voxel.ice") /* Ice */,
                            VoxelMaterialKind::Glass => t("inspector.destructible_voxel.glass") /* Glass */,
                            VoxelMaterialKind::Explosive => t("inspector.destructible_voxel.explosive") /* Explosive */,
                        }
                    };
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.destructible_voxel.base_kind") /* Base Kind: */);
                        egui::ComboBox::from_id_salt(("destruct_mat_base", id.0, sel_slot))
                            .selected_text(vox_mat_label(def.base_kind))
                            .width(105.0)
                            .show_ui(ui, |ui| {
                                for k in [
                                    VoxelMaterialKind::Stone,
                                    VoxelMaterialKind::Wood,
                                    VoxelMaterialKind::Brick,
                                    VoxelMaterialKind::Metal,
                                    VoxelMaterialKind::Ice,
                                    VoxelMaterialKind::Glass,
                                    VoxelMaterialKind::Explosive,
                                ] {
                                    if ui
                                        .selectable_label(def.base_kind == k, vox_mat_label(k))
                                        .clicked()
                                        && def.base_kind != k
                                    {
                                        def.base_kind = k;
                                        slot_changed = true;
                                        slot_discrete = true;
                                    }
                                }
                            });
                    });

                    ui.horizontal(|ui| {
                        ui.label(t("inspector.destructible_voxel.outer") /* Outer: */);
                        if ui.color_edit_button_srgb(&mut def.color).changed() {
                            slot_changed = true;
                        }
                        ui.label(t("inspector.destructible_voxel.inner") /* Inner: */);
                        if ui.color_edit_button_srgb(&mut def.inner_color).changed() {
                            slot_changed = true;
                        }
                        if ui
                            .button(t("common.auto") /* Auto */)
                            .on_hover_text(t("inspector.destructible_voxel.derive_fractured_inner_color_from") /* Derive fractured inner color from outer RGB */)
                            .clicked()
                        {
                            def.inner_color = derive_inner_color(def.color);
                            slot_changed = true;
                            slot_discrete = true;
                        }
                    });

                    slot_changed |= ui
                        .add(
                            egui::Slider::new(&mut def.hardness, 0.05..=20.0)
                                .text(t("inspector.destructible_voxel.hardness") /* Hardness */)
                                .clamping(egui::SliderClamping::Always),
                        )
                        .changed();
                    slot_changed |= ui
                        .add(
                            egui::Slider::new(&mut def.density, 0.05..=20.0)
                                .text(t("inspector.destructible_voxel.density") /* Density */)
                                .clamping(egui::SliderClamping::Always),
                        )
                        .changed();
                    slot_changed |= ui
                        .add(
                            egui::Slider::new(&mut def.flammability, 0.0..=1.0)
                                .text(t("inspector.destructible_voxel.flammability") /* Flammability */)
                                .clamping(egui::SliderClamping::Always),
                        )
                        .changed();
                    slot_changed |= ui
                        .add(
                            egui::Slider::new(&mut def.conductivity, 0.0..=1.0)
                                .text(t("inspector.destructible_voxel.conductivity") /* Conductivity */)
                                .clamping(egui::SliderClamping::Always),
                        )
                        .changed();
                    if ui.checkbox(&mut def.meltable, t("inspector.destructible_voxel.meltable_by_heat") /* Meltable by Heat */).changed() {
                        slot_changed = true;
                        slot_discrete = true;
                    }
                    slot_changed |= ui
                        .add(
                            egui::Slider::new(&mut def.explosive_radius, 0.0..=12.0)
                                .text(t("inspector.destructible_voxel.explosive_radius") /* Explosive Radius */)
                                .suffix(" m")
                                .clamping(egui::SliderClamping::Always),
                        )
                        .changed();
                    if def.explosive_radius > 0.0 {
                        slot_changed |= ui
                            .add(
                                egui::Slider::new(&mut def.explosive_power, 0.5..=20.0)
                                    .text(t("inspector.destructible_voxel.explosive_power") /* Explosive Power */)
                                    .clamping(egui::SliderClamping::Always),
                            )
                            .changed();
                    }
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.destructible_voxel.footprint") /* Footprint: */);
                        egui::ComboBox::from_id_salt(("destruct_mat_fp", id.0, sel_slot))
                            .selected_text(footprint_label(def.footprint))
                            .width(105.0)
                            .show_ui(ui, |ui| {
                                for fp in [
                                    FootprintShape::Chip,
                                    FootprintShape::Square,
                                    FootprintShape::HardDisc,
                                    FootprintShape::Diamond,
                                    FootprintShape::SoftGaussian,
                                    FootprintShape::Cross,
                                    FootprintShape::Star,
                                    FootprintShape::Wedge,
                                ] {
                                    if ui
                                        .selectable_label(def.footprint == fp, footprint_label(fp))
                                        .clicked()
                                        && def.footprint != fp
                                    {
                                        def.footprint = fp;
                                        slot_changed = true;
                                        slot_discrete = true;
                                    }
                                }
                            });
                        let mut ramp_u32 = def.ramp_id as u32;
                        if ui
                            .add(egui::DragValue::new(&mut ramp_u32).range(0..=7).prefix(t("inspector.destructible_voxel.ramp") /* Ramp */))
                            .changed()
                        {
                            def.ramp_id = ramp_u32 as u8;
                            slot_changed = true;
                        }
                    });
                    slot_changed |= ui
                        .add(
                            egui::Slider::new(&mut def.splat_density, 0.1..=1.0)
                                .text(t("inspector.destructible_voxel.splat_density") /* Splat Density */)
                                .clamping(egui::SliderClamping::Always),
                        )
                        .changed();
                    slot_changed |= ui
                        .add(
                            egui::Slider::new(&mut def.color_jitter, 0.0..=0.2)
                                .text(t("inspector.destructible_voxel.color_jitter") /* Color Jitter */)
                                .clamping(egui::SliderClamping::Always),
                        )
                        .changed();
                });

                if slot_changed {
                    dv.palette.set(sel_slot, def);
                    changed = true;
                    discrete_edit |= slot_discrete;
                }
            }
        });

        ui.separator();

        // Reset Voxels + MagicaVoxel .vox Bidirectional Interop buttons
        ui.horizontal_wrapped(|ui| {
            if ui
                .button(t("inspector.destructible_voxel.reset_voxels") /* 🔄 Reset Voxels */)
                .on_hover_text(t("inspector.destructible_voxel.clear_all_carved_damage_overrides") /* Clear all carved damage overrides and restore intact recipe voxels */)
                .clicked()
                && !is_playing
            {
                ui_state
                    .pending_extra_commands
                    .push((EngineCommand::DestructReset { entity: id }, None));
            }
            if !matches!(
                dv.recipe,
                VoxelRecipe::SparseCompressed { .. } | VoxelRecipe::AssetRef { .. }
            ) && ui
                .add_enabled(!is_playing, egui::Button::new(t("inspector.destructible_voxel.convert_to_custom") /* 📦 Convert to Custom */))
                .on_hover_text(t("inspector.destructible_voxel.snapshot_this_procedural_recipe_into") /* Snapshot this procedural recipe into an editable compressed custom voxel grid */)
                .clicked()
            {
                ui_state.pending_bake_destruct_inline = Some(id);
            }
            if ui
                .add_enabled(!is_playing, egui::Button::new(t("inspector.destructible_voxel.import_vox") /* 📥 Import .vox... */))
                .on_hover_text(t("inspector.destructible_voxel.load_magicavoxel_vox_model_directly") /* Load a MagicaVoxel .vox model directly into this destructible voxel grid (preserves 255-color palette & SPXM materials) */)
                .clicked()
            {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter("MagicaVoxel (.vox)", &["vox"])
                    .pick_file()
                {
                    match std::fs::read(&p)
                        .map_err(|e| format!("Failed to read .vox: {e}"))
                        .and_then(|bytes| {
                            engine_assets::codecs::vox_codec::decode_vox_to_destructible(
                                &bytes,
                                dv.voxel_size,
                            )
                        }) {
                        Ok(imported) => {
                            dv.recipe = imported.recipe;
                            dv.palette = imported.palette;
                            dv.sparse_overrides.clear();
                            changed = true;
                            discrete_edit = true;
                            let fname = p
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("model.vox");
                            ui_state.pending_status_message = Some(tf("inspector.destructible_voxel.imported_magicavoxel_fname_into_destructible", &[("fname", &fname), ("palette_count", &dv.palette.len())]) /* Imported MagicaVoxel '{fname}' into destructible grid ({palette_count} custom palette slots) */);
                        }
                        Err(err) => {
                            ui_state.pending_status_message = Some(err);
                        }
                    }
                }
            }
            if ui
                .button(t("inspector.destructible_voxel.export_vox") /* 📤 Export .vox... */)
                .on_hover_text(t("inspector.destructible_voxel.losslessly_export_this_destructible_voxel") /* Losslessly export this destructible voxel grid to MagicaVoxel .vox */)
                .clicked()
            {
                if let Some(mut p) = rfd::FileDialog::new()
                    .set_file_name(format!("{}.vox", bp.name))
                    .add_filter("MagicaVoxel (.vox)", &["vox"])
                    .save_file()
                {
                    if p.extension().is_none() {
                        p.set_extension("vox");
                    }
                    ui_state.pending_export_asset =
                        Some((p, Some(id), Some(engine_assets::codecs::AssetFormat::Vox), None));
                }
            }
        });

        if changed {
            dv.voxel_size = sanitize_voxel_size(dv.voxel_size);
            dv.reset_runtime_state();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("destructible_voxel", &(dv))),
                coalesce_key: if discrete_edit {
                    None
                } else {
                    Some(format!("destruct_vox:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 25. Splat Paint Layer ───────────────────────────

struct SplatPaintLayerInspector;

impl ComponentInspector for SplatPaintLayerInspector {
    fn type_id(&self) -> &'static str {
        "splat_paint_layer"
    }
    fn title(&self) -> &'static str {
        "Splat Paint Layer"
    }
    fn icon(&self) -> &'static str {
        "🎨"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("splat_paint_layer")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("splat_paint_layer", &(SplatPaintLayerComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("splat_paint_layer")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut layer) = bp.get_comp::<SplatPaintLayerComp>("splat_paint_layer") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut changed = false;
        let mut discrete = false;

        ui.horizontal(|ui| {
            if ui.checkbox(&mut layer.enabled, t("common.enabled") /* Enabled */).changed() {
                changed = true;
                discrete = true;
            }
            ui.weak(tf("inspector.splat_paint_layer.ops_ops_count_pbr_slots", &[("ops_count", &layer.ops.len()), ("palette_count", &layer.palette.len())]) /* Ops: {ops_count} | PBR Slots: {palette_count} */);
        });

        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(!is_playing, egui::Button::new(t("inspector.splat_paint_layer.top_moss") /* + Top Moss */))
                .on_hover_text(t("inspector.splat_paint_layer.apply_non_destructive_upward_facing") /* Apply non-destructive upward-facing moss coat (Slot 5: Velvet Moss) */)
                .clicked()
            {
                let slot = if layer.palette.len() >= 5 { Some(5) } else { None };
                ui_state.pending_extra_commands.push((
                    EngineCommand::SplatPaintStroke {
                        entity: id,
                        op: PaintOp::SurfaceCoat {
                            axis: [0.0, 1.0, 0.0],
                            min_dot: 0.45,
                            max_dot: 1.0,
                            min_y: None,
                            max_y: None,
                            color: [110, 195, 78],
                            opacity: 0.92,
                            noise_strength: 0.15,
                            seed: 101,
                            ramp_id: None,
                            footprint: None,
                            material_slot: slot,
                        },
                    },
                    None,
                ));
            }
            if ui
                .add_enabled(!is_playing, egui::Button::new(t("inspector.splat_paint_layer.snow_coat") /* + Snow Coat */))
                .on_hover_text(t("inspector.splat_paint_layer.apply_non_destructive_upward_facing_2") /* Apply non-destructive upward-facing frosted snow coat (Slot 4) */)
                .clicked()
            {
                let slot = if layer.palette.len() >= 4 { Some(4) } else { None };
                ui_state.pending_extra_commands.push((
                    EngineCommand::SplatPaintStroke {
                        entity: id,
                        op: PaintOp::SurfaceCoat {
                            axis: [0.0, 1.0, 0.0],
                            min_dot: 0.55,
                            max_dot: 1.0,
                            min_y: None,
                            max_y: None,
                            color: [236, 246, 255],
                            opacity: 0.95,
                            noise_strength: 0.10,
                            seed: 202,
                            ramp_id: None,
                            footprint: None,
                            material_slot: slot,
                        },
                    },
                    None,
                ));
            }
            if ui
                .add_enabled(
                    !is_playing && !layer.ops.is_empty(),
                    egui::Button::new(t("inspector.splat_paint_layer.clear_all_paint") /* 🧹 Clear All Paint */),
                )
                .clicked()
            {
                ui_state
                    .pending_extra_commands
                    .push((EngineCommand::SplatPaintClear { entity: id }, None));
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.add_enabled_ui(!is_playing, |ui| {
                ui.menu_button(t("inspector.splat_paint_layer.k_surface_pattern") /* 🧱 K.surface Pattern */, |ui| {
                    for &preset in engine_splat::paint::SurfacePatternPreset::ALL {
                        let pat_lbl = match preset {
                            engine_splat::paint::SurfacePatternPreset::MasonryBrick => {
                                t("inspector.splat_paint_layer.masonry_brick") /* Masonry Brick */
                            }
                            engine_splat::paint::SurfacePatternPreset::RoofTiles => {
                                t("inspector.splat_paint_layer.roof_tiles") /* Roof Tiles */
                            }
                            engine_splat::paint::SurfacePatternPreset::WoodGrain => {
                                t("inspector.splat_paint_layer.wood_grain") /* Wood Grain */
                            }
                            engine_splat::paint::SurfacePatternPreset::BrushedMetal => {
                                t("inspector.splat_paint_layer.brushed_metal") /* Brushed Metal */
                            }
                            engine_splat::paint::SurfacePatternPreset::CreviceMoss => {
                                t("inspector.splat_paint_layer.crevice_moss") /* Crevice Moss */
                            }
                            engine_splat::paint::SurfacePatternPreset::ClothStitch => {
                                t("inspector.splat_paint_layer.cloth_stitch") /* Cloth Stitch */
                            }
                            engine_splat::paint::SurfacePatternPreset::CombedFur => {
                                t("inspector.splat_paint_layer.combed_fur") /* Combed Fur */
                            }
                        };
                        if ui.button(pat_lbl).clicked() {
                            let (c1, c2, aniso) = match preset {
                                engine_splat::paint::SurfacePatternPreset::MasonryBrick => ([158, 86, 68], [202, 194, 182], 0.0),
                                engine_splat::paint::SurfacePatternPreset::RoofTiles => ([168, 76, 54], [108, 46, 36], 0.0),
                                engine_splat::paint::SurfacePatternPreset::WoodGrain => ([136, 92, 58], [92, 58, 34], 0.9),
                                engine_splat::paint::SurfacePatternPreset::BrushedMetal => ([178, 186, 198], [134, 142, 156], 1.4),
                                engine_splat::paint::SurfacePatternPreset::CreviceMoss => ([64, 128, 52], [114, 168, 72], 0.0),
                                engine_splat::paint::SurfacePatternPreset::ClothStitch => ([156, 58, 66], [224, 210, 188], 0.0),
                                engine_splat::paint::SurfacePatternPreset::CombedFur => ([152, 114, 82], [198, 162, 122], 1.6),
                            };
                            ui_state.pending_extra_commands.push((
                                EngineCommand::SplatPaintStroke {
                                    entity: id,
                                    op: PaintOp::ProceduralPattern {
                                        preset,
                                        scale: 2.2,
                                        primary_color: c1,
                                        secondary_color: c2,
                                        opacity: 0.92,
                                        anisotropy_boost: aniso,
                                        seed: 17,
                                        material_slot: None,
                                    },
                                },
                                None,
                            ));
                            ui.close_menu();
                        }
                    }
                });
                if ui
                    .small_button(t("inspector.splat_paint_layer.plane_slice") /* ✂ Plane Slice */)
                    .on_hover_text(t("inspector.splat_paint_layer.add_non_destructive_horizontal_half") /* Add non-destructive horizontal half-space plane slice (keeps Y >= 0) */)
                    .clicked()
                {
                    ui_state.pending_extra_commands.push((
                        EngineCommand::SplatPaintStroke {
                            entity: id,
                            op: PaintOp::CropSlice {
                                use_aabb: false,
                                aabb_min: [-2.0, -2.0, -2.0],
                                aabb_max: [2.0, 2.0, 2.0],
                                use_plane: true,
                                plane_origin: [0.0, 0.0, 0.0],
                                plane_normal: [0.0, 1.0, 0.0],
                            },
                        },
                        None,
                    ));
                }
                if ui
                    .small_button(t("inspector.splat_paint_layer.crop_aabb") /* 📦 Crop AABB */)
                    .on_hover_text(t("inspector.splat_paint_layer.add_non_destructive_local_bounding") /* Add non-destructive local bounding-box crop [-1.5..1.5] */)
                    .clicked()
                {
                    ui_state.pending_extra_commands.push((
                        EngineCommand::SplatPaintStroke {
                            entity: id,
                            op: PaintOp::CropSlice {
                                use_aabb: true,
                                aabb_min: [-1.5, -1.5, -1.5],
                                aabb_max: [1.5, 1.5, 1.5],
                                use_plane: false,
                                plane_origin: [0.0, 0.0, 0.0],
                                plane_normal: [0.0, 1.0, 0.0],
                            },
                        },
                        None,
                    ));
                }
            });
        });

        let mut remove_op: Option<usize> = None;
        egui::CollapsingHeader::new(tf("inspector.splat_paint_layer.paint_operations_ops_count", &[("ops_count", &layer.ops.len())]) /* Paint Operations ({ops_count}) */)
            .id_salt(("paint_ops", id.0))
            .default_open(false)
            .show(ui, |ui| {
                if layer.ops.is_empty() {
                    ui.weak(t("inspector.splat_paint_layer.no_paint_ops_yet_switch") /* No paint ops yet. Switch viewport tab to '🎨 Splat Paint' to brush or stamp. */);
                }
                for (i, op) in layer.ops.iter().enumerate() {
                    let summary = match op {
                        PaintOp::Stroke { dabs, style } => tf("inspector.splat_paint_layer.stroke_dabs_count_dabs_slot", &[("dabs_count", &dabs.len()), ("material_slot", &format!("{:?}", style.material_slot)), ("blend", &format!("{:?}", style.blend))]) /* Stroke ({dabs_count} dabs, slot={material_slot}, {blend}) */,
                        PaintOp::ProjectionDecal {
                            builtin_stamp,
                            source_uri,
                            material_slot,
                            ..
                        } => {
                            let src = source_uri
                                .as_deref()
                                .or_else(|| builtin_stamp.map(|s| s.label()))
                                .unwrap_or("Stamp");
                            tf("inspector.splat_paint_layer.decal_src_slot_material_slot", &[("src", &src), ("material_slot", &format!("{:?}", material_slot))]) /* Decal ({src}, slot={material_slot}) */
                        }
                        PaintOp::SurfaceCoat {
                            min_dot,
                            material_slot,
                            ..
                        } => tf("inspector.splat_paint_layer.surfacecoat_dot_min_dot_slot", &[("min_dot", &format!("{:.2}", min_dot)), ("material_slot", &format!("{:?}", material_slot))]) /* SurfaceCoat (dot>={min_dot}, slot={material_slot}) */,
                        PaintOp::ProceduralPattern { preset, scale, .. } => tf("inspector.splat_paint_layer.k_surface_label_scale_scale", &[("label", &preset.label()), ("scale", &format!("{:.1}", scale))]) /* K.surface {label} (scale={scale}) */,
                        PaintOp::FlowDirection { dabs, anisotropy, .. } => tf("inspector.splat_paint_layer.s_brush_flow_dabs_count", &[("dabs_count", &dabs.len()), ("anisotropy", &format!("{:.1}", anisotropy))]) /* S.brush Flow ({dabs_count} dabs, aniso={anisotropy}) */,
                        PaintOp::CropSlice { use_aabb, use_plane, .. } => tf("inspector.splat_paint_layer.cropslice_aabb_use_aabb_plane", &[("use_aabb", &use_aabb), ("use_plane", &use_plane)]) /* CropSlice (aabb={use_aabb}, plane={use_plane}) */,
                        PaintOp::SculptDisplace { kind, radius, .. } => tf("inspector.splat_paint_layer.splatsculpt_kind_r_radius", &[("kind", &format!("{:?}", kind)), ("radius", &format!("{:.2}", radius))]) /* SplatSculpt ({kind}, r={radius}) */,
                    };
                    ui.horizontal(|ui| {
                        ui.small(format!("#{}: {summary}", i + 1));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("✖").clicked() {
                                remove_op = Some(i);
                            }
                        });
                    });
                }
            });
        if let Some(idx) = remove_op {
            layer.ops.remove(idx);
            changed = true;
            discrete = true;
        }

        egui::CollapsingHeader::new(tf("inspector.splat_paint_layer.pbr_paint_palette_palette_count", &[("palette_count", &layer.palette.len())]) /* PBR Paint Palette ({palette_count} slots) */)
            .id_salt(("paint_pal", id.0))
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if layer.palette.len() < MAX_PAINT_PALETTE
                        && ui.small_button(t("inspector.splat_paint_layer.add_slot") /* + Add Slot */).clicked()
                    {
                        let next_idx = layer.palette.len() + 1;
                        layer.palette.push(PaintMaterialPreset {
                            name: format!("Custom Slot {next_idx}"),
                            metallic: 0.0,
                            roughness: 0.5,
                            specular: 0.5,
                            emissive_intensity: 0.0,
                            emissive_color: [1.0, 0.9, 0.5],
                            shading_model: 1,
                            clearcoat: 0.0,
                            clearcoat_roughness: 0.12,
                            subsurface_opacity: 0.0,
                            subsurface_color: [255, 190, 150],
                        });
                        changed = true;
                        discrete = true;
                    }
                    if ui.small_button(t("inspector.splat_paint_layer.reset_defaults") /* Reset Defaults */).clicked() {
                        layer.palette = PaintMaterialPreset::default_palette();
                        changed = true;
                        discrete = true;
                    }
                });
                let mut remove_slot: Option<usize> = None;
                for (si, slot) in layer.palette.iter_mut().enumerate() {
                    let slot_num = si + 1;
                    egui::CollapsingHeader::new(tf("inspector.splat_paint_layer.slot_slot_num_name", &[("slot_num", &slot_num), ("name", &slot.name)]) /* Slot {slot_num}: {name} */)
                        .id_salt(("paint_slot", id.0, si))
                        .default_open(false)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(t("inspector.splat_paint_layer.name") /* Name: */);
                                if ui.text_edit_singleline(&mut slot.name).changed() {
                                    changed = true;
                                }
                                if ui.small_button("✖").clicked() {
                                    remove_slot = Some(si);
                                }
                            });
                            changed |= ui
                                .add(egui::Slider::new(&mut slot.metallic, 0.0..=1.0).text(t("common.metallic") /* Metallic */))
                                .changed();
                            changed |= ui
                                .add(egui::Slider::new(&mut slot.roughness, 0.04..=1.0).text(t("common.roughness") /* Roughness */))
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut slot.emissive_intensity, 0.0..=12.0)
                                        .text(t("inspector.splat_paint_layer.emissive_int") /* Emissive Int */),
                                )
                                .changed();
                            if slot.emissive_intensity > 0.0 {
                                changed |= edit_rgb_f32(ui, t("inspector.splat_paint_layer.emissive_rgb") /* Emissive RGB */, &mut slot.emissive_color);
                            }
                            changed |= ui
                                .add(egui::Slider::new(&mut slot.clearcoat, 0.0..=1.0).text(t("inspector.splat_paint_layer.clearcoat") /* ClearCoat */))
                                .changed();
                            let sm_label = match slot.shading_model {
                                0 => t("common.unlit") /* Unlit */,
                                1 => t("inspector.splat_paint_layer.defaultlit") /* DefaultLit */,
                                2 => t("inspector.splat_paint_layer.subsurface") /* Subsurface */,
                                3 => t("inspector.splat_paint_layer.twosidedfoliage") /* TwoSidedFoliage */,
                                4 => t("inspector.splat_paint_layer.clearcoat_2") /* ClearCoat */,
                                _ => t("inspector.splat_paint_layer.cloth") /* Cloth */,
                            };
                            egui::ComboBox::from_id_salt(("paint_sm", id.0, si))
                                .selected_text(sm_label)
                                .show_ui(ui, |ui| {
                                    for (v, lbl) in [
                                        (0u8, t("common.unlit") /* Unlit */),
                                        (1, t("inspector.splat_paint_layer.defaultlit") /* DefaultLit */),
                                        (2, t("inspector.splat_paint_layer.subsurface") /* Subsurface */),
                                        (3, t("inspector.splat_paint_layer.twosidedfoliage") /* TwoSidedFoliage */),
                                        (4, t("inspector.splat_paint_layer.clearcoat_2") /* ClearCoat */),
                                        (5, t("inspector.splat_paint_layer.cloth") /* Cloth */),
                                    ] {
                                        if ui.selectable_label(slot.shading_model == v, lbl).clicked() {
                                            slot.shading_model = v;
                                            changed = true;
                                            discrete = true;
                                        }
                                    }
                                });
                        });
                }
                if let Some(si) = remove_slot {
                    layer.palette.remove(si);
                    changed = true;
                    discrete = true;
                }
            });

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("splat_paint_layer", &(layer))),
                coalesce_key: if discrete {
                    None
                } else {
                    Some(format!("splat_paint:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 26. 2D Sprite Extrude ───────────────────────────

struct SpriteExtrudeInspector;

impl ComponentInspector for SpriteExtrudeInspector {
    fn type_id(&self) -> &'static str {
        "sprite_extrude"
    }
    fn title(&self) -> &'static str {
        "2D Sprite Extrude"
    }
    fn icon(&self) -> &'static str {
        "🖼"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("sprite_extrude")
    }
    fn add_default(&self, _bp: &EntityBlueprint, next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("sprite_extrude", &(SpriteExtrudeComp {
                outline_group_id: next_kind_id,
                ..Default::default()
            }))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("sprite_extrude")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut sp) = bp.get_comp::<SpriteExtrudeComp>("sprite_extrude") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut changed = false;
        let mut discrete = false;

        ui.horizontal_wrapped(|ui| {
            ui.label(t("inspector.sprite_extrude.source") /* Source: */);
            egui::ComboBox::from_id_salt(("sprite_builtin", id.0))
                .selected_text(if sp.source_uri.is_some() {
                    t("inspector.sprite_extrude.custom_png") /* Custom PNG */
                } else {
                    sp.builtin_sprite.label()
                })
                .width(120.0)
                .show_ui(ui, |ui| {
                    for s in BuiltInSprite::ALL {
                        if ui
                            .selectable_label(sp.source_uri.is_none() && sp.builtin_sprite == s, s.label())
                            .clicked()
                        {
                            sp.builtin_sprite = s;
                            sp.source_uri = None;
                            changed = true;
                            discrete = true;
                        }
                    }
                });
            if ui.small_button(t("inspector.sprite_extrude.browse_png") /* 📂 Browse PNG... */).clicked() {
                if let Some(p) = rfd::FileDialog::new()
                    .add_filter(t("inspector.sprite_extrude.png_sprite") /* PNG Sprite */, &["png"])
                    .pick_file()
                {
                    sp.source_uri = Some(p.to_string_lossy().replace('\\', "/"));
                    changed = true;
                    discrete = true;
                }
            }
            if sp.source_uri.is_some() && ui.small_button(t("inspector.sprite_extrude.clear_png") /* Clear PNG */).clicked() {
                sp.source_uri = None;
                changed = true;
                discrete = true;
            }
        });
        if let Some(ref uri) = sp.source_uri {
            ui.small(format!("PNG: {uri}"));
        }

        let prof_name = match sp.profile {
            SpriteExtrudeProfile::Flat { .. } => "Flat",
            SpriteExtrudeProfile::Beveled { .. } => "Beveled",
            SpriteExtrudeProfile::Inflated { .. } => "Inflated (EDT Pillow)",
            SpriteExtrudeProfile::Heightmap { .. } => "Heightmap",
        };
        let prof_choices: &[(&str, &str)] = &[
            ("Flat", t("inspector.sprite_extrude.flat") /* Flat */),
            ("Beveled", t("inspector.sprite_extrude.beveled") /* Beveled */),
            ("Inflated (EDT Pillow)", t("inspector.sprite_extrude.inflated_edt_pillow") /* Inflated (EDT Pillow) */),
            ("Heightmap", t("inspector.sprite_extrude.heightmap") /* Heightmap */),
        ];
        let prof_disp = prof_choices
            .iter()
            .find(|(k, _)| *k == prof_name)
            .map(|(_, d)| *d)
            .unwrap_or(prof_name);
        ui.horizontal(|ui| {
            ui.label(t("inspector.sprite_extrude.profile") /* Profile: */);
            egui::ComboBox::from_id_salt(("sprite_prof", id.0))
                .selected_text(prof_disp)
                .width(148.0)
                .show_ui(ui, |ui| {
                    for &(name, disp) in prof_choices {
                        if ui.selectable_label(prof_name == name, disp).clicked() && prof_name != name {
                            sp.profile = match name {
                                "Flat" => SpriteExtrudeProfile::Flat { depth_layers: 3 },
                                "Beveled" => SpriteExtrudeProfile::Beveled {
                                    depth_layers: 4,
                                    bevel_layers: 1,
                                },
                                "Inflated (EDT Pillow)" => SpriteExtrudeProfile::Inflated {
                                    max_depth_layers: 6,
                                    roundness: 0.85,
                                },
                                _ => SpriteExtrudeProfile::Heightmap {
                                    height_uri: None,
                                    max_depth_layers: 6,
                                    mirror_back: true,
                                },
                            };
                            changed = true;
                            discrete = true;
                        }
                    }
                });
        });

        match &mut sp.profile {
            SpriteExtrudeProfile::Flat { depth_layers } => {
                changed |= ui
                    .add(egui::Slider::new(depth_layers, 1..=32).text(t("inspector.sprite_extrude.depth_layers") /* Depth Layers */))
                    .changed();
            }
            SpriteExtrudeProfile::Beveled {
                depth_layers,
                bevel_layers,
            } => {
                changed |= ui
                    .add(egui::Slider::new(depth_layers, 1..=32).text(t("inspector.sprite_extrude.depth_layers") /* Depth Layers */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(bevel_layers, 0..=8).text(t("inspector.sprite_extrude.bevel_layers") /* Bevel Layers */))
                    .changed();
            }
            SpriteExtrudeProfile::Inflated {
                max_depth_layers,
                roundness,
            } => {
                changed |= ui
                    .add(egui::Slider::new(max_depth_layers, 2..=32).text(t("inspector.sprite_extrude.max_depth") /* Max Depth */))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(roundness, 0.1..=2.0).text(t("inspector.sprite_extrude.roundness") /* Roundness */))
                    .changed();
            }
            SpriteExtrudeProfile::Heightmap {
                height_uri,
                max_depth_layers,
                mirror_back,
            } => {
                ui.horizontal(|ui| {
                    if ui.small_button(t("inspector.sprite_extrude.heightmap_png") /* 📂 Heightmap PNG... */).clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter(t("inspector.sprite_extrude.heightmap_png_2") /* Heightmap PNG */, &["png"])
                            .pick_file()
                        {
                            *height_uri = Some(p.to_string_lossy().replace('\\', "/"));
                            changed = true;
                            discrete = true;
                        }
                    }
                    if height_uri.is_some() && ui.small_button(t("inspector.sprite_extrude.clear") /* Clear */).clicked() {
                        *height_uri = None;
                        changed = true;
                        discrete = true;
                    }
                });
                if let Some(h) = height_uri.as_deref() {
                    ui.small(tf("inspector.sprite_extrude.height_h", &[("h", &h)]) /* Height: {h} */);
                }
                changed |= ui
                    .add(egui::Slider::new(max_depth_layers, 1..=32).text(t("inspector.sprite_extrude.max_depth") /* Max Depth */))
                    .changed();
                changed |= ui.checkbox(mirror_back, t("inspector.sprite_extrude.mirror_back") /* Mirror Back */).changed();
            }
        }

        changed |= ui
            .add(egui::Slider::new(&mut sp.pixel_size, 0.02..=0.50).text(t("inspector.sprite_extrude.pixel_size") /* Pixel Size */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut sp.alpha_threshold, 1..=255).text(t("inspector.sprite_extrude.alpha_thresh") /* Alpha Thresh */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut sp.side_darken, 0.35..=1.0).text(t("inspector.sprite_extrude.side_darken") /* Side Darken */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut sp.outline_darken, 0.0..=0.6).text(t("inspector.sprite_extrude.edge_darken") /* Edge Darken */))
            .changed();

        ui.horizontal(|ui| {
            ui.label(t("inspector.sprite_extrude.footprint") /* Footprint: */);
            egui::ComboBox::from_id_salt(("sprite_fp", id.0))
                .selected_text(footprint_shape_label(sp.footprint))
                .show_ui(ui, |ui| {
                    for fp in FootprintShape::ALL {
                        if ui.selectable_label(sp.footprint == fp, footprint_shape_label(fp)).clicked() {
                            sp.footprint = fp;
                            changed = true;
                            discrete = true;
                        }
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.sprite_extrude.ramp") /* Ramp: */);
            changed |= ui
                .add(egui::DragValue::new(&mut sp.ramp_id).range(0..=255))
                .changed();
            ui.label(t("inspector.sprite_extrude.outline_grp") /* Outline Grp: */);
            changed |= ui
                .add(egui::DragValue::new(&mut sp.outline_group_id))
                .changed();
        });

        ui.separator();
        if ui
            .add_enabled(
                !is_playing,
                egui::Button::new(t("inspector.sprite_extrude.convert_to_destructible_voxel") /* 💥 Convert to Destructible Voxel */),
            )
            .on_hover_text(t("inspector.sprite_extrude.convert_this_2d_extruded_pixel") /* Convert this 2D extruded pixel sprite into a live DestructibleVoxelComp (Undoable)! */)
            .clicked()
        {
            ui_state.pending_extra_commands.push((
                EngineCommand::SpriteExtrudeToDestructible { entity: id },
                None,
            ));
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("sprite_extrude", &(sp))),
                coalesce_key: if discrete {
                    None
                } else {
                    Some(format!("sprite_extrude:{}", id.0))
                },
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 40. Smolder Volume ───────────────────────────

struct VolumeInspector;

impl ComponentInspector for VolumeInspector {
    fn type_id(&self) -> &'static str {
        "volume"
    }
    fn title(&self) -> &'static str {
        "Smolder Volume"
    }
    fn icon(&self) -> &'static str {
        "💨"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("volume")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("volume", &VolumeComp::smoke_preset())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("volume")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut vc) = bp.get_comp::<VolumeComp>("volume") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut changed = false;

        ui.add_enabled_ui(!is_playing, |ui| {
            changed |= ui.checkbox(&mut vc.enabled, t("common.enabled") /* Enabled */).changed();
            ui.horizontal(|ui| {
                ui.label(t("common.preset") /* Preset: */);
                if ui.small_button(t("inspector.volume.smoke") /* Smoke */).clicked() {
                    vc = VolumeComp::smoke_preset();
                    changed = true;
                }
                if ui.small_button(t("inspector.volume.fire") /* Fire */).clicked() {
                    vc = VolumeComp::fire_preset();
                    changed = true;
                }
                if ui.small_button(t("inspector.volume.cloud") /* Cloud */).clicked() {
                    vc = VolumeComp::cloud_preset();
                    changed = true;
                }
                if ui.small_button(t("inspector.volume.fluid_sim") /* Fluid Sim */).clicked() {
                    vc = VolumeComp::fluid_sim_preset();
                    changed = true;
                }
            });

            let src_label = match &vc.source {
                VolumeSourceKind::Procedural { .. } => t("inspector.volume.procedural_sdf_fbm") /* Procedural SDF/FBM */,
                VolumeSourceKind::SparseAsset { .. } => t("inspector.volume.sparse_cvol_asset") /* Sparse .cvol Asset */,
                VolumeSourceKind::FluidSim { .. } => t("inspector.volume.gpu_3d_fluid_sim") /* GPU 3D Fluid Sim */,
                VolumeSourceKind::MpmInject { .. } => t("inspector.volume.mls_mpm_particle_inject") /* MLS-MPM Particle Inject */,
            };
            egui::ComboBox::from_id_salt(("vol_src", id.0))
                .selected_text(src_label)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(
                            matches!(vc.source, VolumeSourceKind::Procedural { .. }),
                            t("inspector.volume.procedural_sdf_fbm") /* Procedural SDF/FBM */,
                        )
                        .clicked()
                    {
                        vc.source = VolumeSourceKind::Procedural {
                            shape: VolumeProceduralShape::Sphere,
                            fbm_octaves: 3,
                            fbm_scale: 3.5,
                            scroll_vel: [0.0, -0.35, 0.0],
                            edge_softness: 0.25,
                        };
                        changed = true;
                    }
                    if ui
                        .selectable_label(
                            matches!(vc.source, VolumeSourceKind::SparseAsset { .. }),
                            t("inspector.volume.sparse_cvol_asset") /* Sparse .cvol Asset */,
                        )
                        .clicked()
                    {
                        vc.source = VolumeComp::smoke_preset().source;
                        changed = true;
                    }
                    if ui
                        .selectable_label(
                            matches!(vc.source, VolumeSourceKind::FluidSim { .. }),
                            t("inspector.volume.gpu_3d_fluid_sim") /* GPU 3D Fluid Sim */,
                        )
                        .clicked()
                    {
                        vc.source = VolumeComp::fluid_sim_preset().source;
                        changed = true;
                    }
                    if ui
                        .selectable_label(
                            matches!(vc.source, VolumeSourceKind::MpmInject { .. }),
                            t("inspector.volume.mls_mpm_particle_inject") /* MLS-MPM Particle Inject */,
                        )
                        .clicked()
                    {
                        vc.source = VolumeSourceKind::MpmInject {
                            source_tag: String::new(),
                            splat_radius: 0.28,
                            inject_density: 1.2,
                        };
                        changed = true;
                    }
                });

            match &mut vc.source {
                VolumeSourceKind::Procedural {
                    shape,
                    fbm_octaves,
                    fbm_scale,
                    scroll_vel,
                    edge_softness,
                } => {
                    let proc_sh_lbl = |sh: VolumeProceduralShape| -> &'static str {
                        match sh {
                            VolumeProceduralShape::Sphere => t("common.sphere") /* Sphere */,
                            VolumeProceduralShape::Box => t("common.box") /* Box */,
                            VolumeProceduralShape::Cylinder => t("common.cylinder") /* Cylinder */,
                            VolumeProceduralShape::Plume => t("inspector.volume.rising_plume") /* Rising Plume */,
                        }
                    };
                    egui::ComboBox::from_id_salt(("vol_proc_shape", id.0))
                        .selected_text(proc_sh_lbl(*shape))
                        .show_ui(ui, |ui| {
                            for sh in VolumeProceduralShape::ALL {
                                changed |= ui
                                    .selectable_value(shape, sh, proc_sh_lbl(sh))
                                    .changed();
                            }
                        });
                    changed |= ui.add(egui::Slider::new(fbm_octaves, 0..=4).text(t("inspector.volume.fbm_octaves") /* FBM Octaves */)).changed();
                    changed |= ui.add(egui::Slider::new(fbm_scale, 0.5..=12.0).text(t("inspector.volume.fbm_scale") /* FBM Scale */)).changed();
                    changed |= ui.add(egui::Slider::new(edge_softness, 0.04..=0.5).text(t("inspector.volume.edge_softness") /* Edge Softness */)).changed();
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.volume.scroll") /* Scroll: */);
                        changed |= drag_vec3(ui, scroll_vel, 0.05);
                    });
                }
                VolumeSourceKind::SparseAsset {
                    uri,
                    preset,
                    bake_res,
                    frame_rate,
                    looping,
                    ..
                } => {
                    ui.horizontal(|ui| {
                        ui.label(".cvol URI:");
                        changed |= ui
                            .add(
                                egui::TextEdit::singleline(uri)
                                    .hint_text(t("inspector.volume.procedural_preset") /* (procedural preset) */)
                                    .desired_width(130.0),
                            )
                            .changed();
                    });
                    let vpk_lbl = |pk: engine_volume::VolumePresetKind| -> &'static str {
                        match pk {
                            engine_volume::VolumePresetKind::SmokePlume => t("inspector.volume.smokeplume") /* SmokePlume */,
                            engine_volume::VolumePresetKind::CumulusCloud => t("inspector.volume.cumuluscloud") /* CumulusCloud */,
                            engine_volume::VolumePresetKind::ExplosionFireball => t("inspector.volume.explosionfireball") /* ExplosionFireball */,
                            engine_volume::VolumePresetKind::ToxicMist => t("inspector.volume.toxicmist") /* ToxicMist */,
                        }
                    };
                    egui::ComboBox::from_id_salt(("vol_preset", id.0))
                        .selected_text(vpk_lbl(*preset))
                        .show_ui(ui, |ui| {
                            for pk in [
                                engine_volume::VolumePresetKind::SmokePlume,
                                engine_volume::VolumePresetKind::CumulusCloud,
                                engine_volume::VolumePresetKind::ExplosionFireball,
                                engine_volume::VolumePresetKind::ToxicMist,
                            ] {
                                changed |= ui.selectable_value(preset, pk, vpk_lbl(pk)).changed();
                            }
                        });
                    changed |= ui.add(egui::Slider::new(bake_res, 16..=64).text(t("inspector.volume.bake_res") /* Bake Res */)).changed();
                    changed |= ui.add(egui::Slider::new(frame_rate, 1.0..=30.0).text(t("inspector.volume.fps") /* FPS */)).changed();
                    changed |= ui.checkbox(looping, t("inspector.volume.loop_animation") /* Loop Animation */).changed();
                }
                VolumeSourceKind::FluidSim {
                    buoyancy,
                    vorticity,
                    dissipation,
                    fuel_rate,
                    emitter_radius,
                    ..
                } => {
                    changed |= ui.add(egui::Slider::new(buoyancy, 0.0..=8.0).text(t("inspector.volume.buoyancy") /* Buoyancy */)).changed();
                    changed |= ui.add(egui::Slider::new(vorticity, 0.0..=6.0).text(t("inspector.volume.vorticity") /* Vorticity */)).changed();
                    changed |= ui.add(egui::Slider::new(dissipation, 0.85..=0.999).text(t("inspector.volume.dissipation") /* Dissipation */)).changed();
                    changed |= ui.add(egui::Slider::new(fuel_rate, 0.0..=2.5).text(t("inspector.volume.fuel_rate") /* Fuel Rate */)).changed();
                    changed |= ui.add(egui::Slider::new(emitter_radius, 0.08..=0.45).text(t("inspector.volume.emitter_radius") /* Emitter Radius */)).changed();
                }
                VolumeSourceKind::MpmInject {
                    splat_radius,
                    inject_density,
                    ..
                } => {
                    changed |= ui.add(egui::Slider::new(splat_radius, 0.08..=0.8).text(t("inspector.volume.splat_radius") /* Splat Radius */)).changed();
                    changed |= ui.add(egui::Slider::new(inject_density, 0.1..=4.0).text(t("inspector.volume.inject_density") /* Inject Density */)).changed();
                }
            }

            ui.separator();
            changed |= edit_rgb_f32(ui, t("inspector.volume.albedo") /* Albedo */, &mut vc.albedo);
            changed |= ui.add(egui::Slider::new(&mut vc.density_scale, 0.0..=10.0).text(t("inspector.volume.density") /* Density */)).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.absorption_scale, 0.1..=4.0).text(t("inspector.volume.absorption") /* Absorption */)).changed();
            changed |= edit_rgb_f32(ui, t("inspector.volume.emissive") /* Emissive */, &mut vc.emissive_color);
            changed |= ui.add(egui::Slider::new(&mut vc.emissive_intensity, 0.0..=10.0).text(t("inspector.volume.emissive_int") /* Emissive Int. */)).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.blackbody_temp_k, 0.0..=6500.0).text(t("inspector.volume.blackbody_k") /* Blackbody K */)).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.blackbody_intensity, 0.0..=10.0).text(t("inspector.volume.blackbody_int") /* Blackbody Int. */)).changed();

            ui.separator();
            changed |= ui.add(egui::Slider::new(&mut vc.phase_g_forward, -0.85..=0.85).text(t("inspector.volume.phase_g_fwd") /* Phase g Fwd */)).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.phase_g_back, -0.85..=0.85).text(t("inspector.volume.phase_g_back") /* Phase g Back */)).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.phase_lobe_blend, 0.0..=1.0).text(t("inspector.volume.lobe_blend") /* Lobe Blend */)).changed();
            changed |= ui.add(egui::Slider::new(&mut vc.multi_scatter_strength, 0.0..=1.0).text(t("inspector.volume.multi_scatter") /* Multi-Scatter */)).changed();

            ui.separator();
            changed |= ui.checkbox(&mut vc.cast_volumetric_shadow, t("inspector.volume.cast_volumetric_shadow") /* Cast Volumetric Shadow */).changed();
            changed |= ui.checkbox(&mut vc.receive_shadows, t("inspector.volume.receive_shadows") /* Receive Shadows */).changed();
            egui::ComboBox::from_id_salt(("vol_stylize", id.0))
                .selected_text(vol_stylize_label(vc.stylize_mode))
                .show_ui(ui, |ui| {
                    for sm in VolumeStylizeMode::ALL {
                        changed |= ui.selectable_value(&mut vc.stylize_mode, sm, vol_stylize_label(sm)).changed();
                    }
                });

            ui.separator();
            egui::CollapsingHeader::new(t("inspector.volume.iridescent_multi_band_clouds") /* Iridescent Multi-Band Clouds */)
                .id_salt(("vol_bands", id.0))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui.button(t("inspector.volume.add_band_stop") /* + Add Band Stop */).clicked() && vc.band_palette.len() < 4 {
                            let preset = match vc.band_palette.len() {
                                0 => [1.0, 0.45, 0.72, 1.0],
                                1 => [0.35, 0.88, 1.0, 1.0],
                                2 => [0.98, 0.85, 0.35, 1.0],
                                _ => [0.65, 0.55, 1.0, 1.0],
                            };
                            vc.band_palette.push(preset);
                            changed = true;
                        }
                        if ui.button(t("inspector.volume.clear_bands") /* Clear Bands */).clicked() && !vc.band_palette.is_empty() {
                            vc.band_palette.clear();
                            changed = true;
                        }
                    });
                    if !vc.band_palette.is_empty() {
                        changed |= ui
                            .add(egui::Slider::new(&mut vc.band_softness, 0.05..=1.0).text(t("inspector.volume.band_softness") /* Band Softness */))
                            .changed();
                        for (bi, stop) in vc.band_palette.iter_mut().enumerate() {
                            ui.push_id(bi, |ui| {
                                ui.horizontal(|ui| {
                                    let mut rgb = [stop[0], stop[1], stop[2]];
                                    if ui.color_edit_button_rgb(&mut rgb).changed() {
                                        stop[0] = rgb[0];
                                        stop[1] = rgb[1];
                                        stop[2] = rgb[2];
                                        changed = true;
                                    }
                                    changed |= ui
                                        .add(egui::DragValue::new(&mut stop[3]).speed(0.05).range(0.0..=3.0).prefix(t("inspector.volume.w") /* W: */))
                                        .changed();
                                    if bi < 4 {
                                        changed |= ui
                                            .add(egui::DragValue::new(&mut vc.band_flow_speeds[bi]).speed(0.02).range(-2.0..=2.0).prefix(t("inspector.volume.spd") /* Spd: */))
                                            .changed();
                                    }
                                });
                            });
                        }
                    }
                });
        });

        if !is_playing && changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("volume", &vc)),
                coalesce_key: Some(format!("volume:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── Shared UI Helpers ───────────────────────────

fn edit_rgb_f32(ui: &mut egui::Ui, label: &str, col: &mut [f32; 3]) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(label);
        let mut rgb = [
            (col[0].clamp(0.0, 1.0) * 255.0).round() as u8,
            (col[1].clamp(0.0, 1.0) * 255.0).round() as u8,
            (col[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        ];
        if ui.color_edit_button_srgb(&mut rgb).changed() {
            *col = [
                rgb[0] as f32 / 255.0,
                rgb[1] as f32 / 255.0,
                rgb[2] as f32 / 255.0,
            ];
            changed = true;
        }
    });
    changed
}

fn draw_axis_pill(ui: &mut egui::Ui, label: &str, color: egui::Color32, val: &mut f32, speed: f32) -> bool {
    let mut changed = false;
    ui.spacing_mut().item_spacing.x = 0.0;
    let (badge_rect, _) = ui.allocate_exact_size(egui::vec2(14.0, 18.0), egui::Sense::hover());
    ui.painter().rect_filled(
        badge_rect,
        egui::CornerRadius { nw: 3, sw: 3, ne: 0, se: 0 },
        color,
    );
    ui.painter().text(
        badge_rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        egui::FontId::proportional(10.5),
        egui::Color32::WHITE,
    );
    changed |= ui
        .add(
            egui::DragValue::new(val)
                .speed(speed)
                .max_decimals(3),
        )
        .changed();
    changed
}

fn drag_vec3_ue5(ui: &mut egui::Ui, v: &mut [f32; 3], speed: f32) -> bool {
    let mut c = false;
    c |= ui.horizontal(|ui| draw_axis_pill(ui, "X", crate::theme::AXIS_X, &mut v[0], speed)).inner;
    ui.add_space(3.0);
    c |= ui.horizontal(|ui| draw_axis_pill(ui, "Y", crate::theme::AXIS_Y, &mut v[1], speed)).inner;
    ui.add_space(3.0);
    c |= ui.horizontal(|ui| draw_axis_pill(ui, "Z", crate::theme::AXIS_Z, &mut v[2], speed)).inner;
    c
}

fn drag_vec3(ui: &mut egui::Ui, v: &mut [f32; 3], speed: f32) -> bool {
    drag_vec3_ue5(ui, v, speed)
}

fn drag_vec3_clamped(
    ui: &mut egui::Ui,
    v: &mut [f32; 3],
    speed: f32,
    range: std::ops::RangeInclusive<f32>,
) -> bool {
    let mut c = false;
    c |= ui
        .add(
            egui::DragValue::new(&mut v[0])
                .speed(speed)
                .range(range.clone())
                .prefix("X:"),
        )
        .changed();
    c |= ui
        .add(
            egui::DragValue::new(&mut v[1])
                .speed(speed)
                .range(range.clone())
                .prefix("Y:"),
        )
        .changed();
    c |= ui
        .add(
            egui::DragValue::new(&mut v[2])
                .speed(speed)
                .range(range)
                .prefix("Z:"),
        )
        .changed();
    c
}

fn sdf_shape_label(s: &SdfShape) -> &'static str {
    match s {
        SdfShape::Sphere { .. } => "Sphere",
        SdfShape::Box { .. } => "Box",
        SdfShape::RoundBox { .. } => "RoundBox",
        SdfShape::Cylinder { .. } => "Cylinder",
        SdfShape::Capsule { .. } => "Capsule",
        SdfShape::Torus { .. } => "Torus",
        SdfShape::Cone { .. } => "Cone",
        SdfShape::Ellipsoid { .. } => "Ellipsoid",
        SdfShape::RoundedCone { .. } => "RoundedCone",
        SdfShape::HexPrism { .. } => "HexPrism",
        SdfShape::Pyramid { .. } => "Pyramid",
        SdfShape::Link { .. } => "Link",
        SdfShape::SplineTube { .. } => "SplineTube",
        SdfShape::LatheProfile { .. } => "LatheProfile",
        SdfShape::ExtrudePolygon { .. } => "ExtrudePolygon",
        SdfShape::SplineSweep { .. } => "SplineSweep",
        SdfShape::TextExtrude { .. } => "TextExtrude",
    }
}

fn csg_op_label(op: CsgOp) -> &'static str {
    match op {
        CsgOp::Union => "Union",
        CsgOp::Subtract => "Subtract",
        CsgOp::Intersect => "Intersect",
        CsgOp::SmoothUnion { .. } => "SmoothUnion",
        CsgOp::SmoothSubtract { .. } => "SmoothSubtract",
        CsgOp::SmoothIntersect { .. } => "SmoothIntersect",
    }
}

fn sdf_modifier_label(m: &SdfModifier) -> &'static str {
    match m {
        SdfModifier::Mirror { .. } => t("inspector.volume.mirror") /* Mirror */,
        SdfModifier::Twist { .. } => t("inspector.volume.twist") /* Twist */,
        SdfModifier::Bend { .. } => t("inspector.volume.bend") /* Bend */,
        SdfModifier::Taper { .. } => t("inspector.volume.taper") /* Taper */,
        SdfModifier::OnionShell { .. } => t("inspector.volume.onionshell") /* OnionShell */,
        SdfModifier::Round { .. } => t("inspector.volume.round") /* Round */,
        SdfModifier::RepeatFinite { .. } => t("inspector.volume.repeatfinite") /* RepeatFinite */,
        SdfModifier::RadialArray { .. } => t("inspector.volume.radialarray") /* RadialArray */,
        SdfModifier::DisplaceNoise { .. } => t("inspector.volume.displacenoise") /* DisplaceNoise */,
        SdfModifier::VoxelSurface { .. } => t("inspector.volume.voxelsurface") /* VoxelSurface */,
        SdfModifier::FacetedSurface { .. } => t("inspector.volume.facetedsurface") /* FacetedSurface */,
    }
}

fn edit_sdf_axis(ui: &mut egui::Ui, salt: impl std::hash::Hash, axis: &mut SdfAxis) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(t("inspector.volume.axis") /* Axis: */);
        let lbl = match *axis {
            SdfAxis::X => "X",
            SdfAxis::Y => "Y",
            SdfAxis::Z => "Z",
        };
        egui::ComboBox::from_id_salt(salt)
            .selected_text(lbl)
            .width(52.0)
            .show_ui(ui, |ui| {
                for (a, name) in [(SdfAxis::X, "X"), (SdfAxis::Y, "Y"), (SdfAxis::Z, "Z")] {
                    if ui.selectable_label(*axis == a, name).clicked() && *axis != a {
                        *axis = a;
                        changed = true;
                    }
                }
            });
    });
    changed
}

// ─────────────────────────── 28. CharacterController ───────────────────────────

struct CharacterControllerInspector;

impl ComponentInspector for CharacterControllerInspector {
    fn type_id(&self) -> &'static str {
        "character_controller"
    }
    fn title(&self) -> &'static str {
        "Character Controller (KCC)"
    }
    fn icon(&self) -> &'static str {
        "🏃"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("character_controller")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("character_controller", &(CharacterControllerComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("character_controller")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut cc) = bp.get_comp::<CharacterControllerComp>("character_controller") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut continuous_changed = false;
        let mut discrete_changed = false;

        if is_playing {
            if let Some(ref snap) = ui_state.viewport_ctx.char_snapshot {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let status = if snap.grounded {
                            t("inspector.character_controller.grounded") /* GROUNDED */
                        } else {
                            t("inspector.character_controller.airborne") /* AIRBORNE */
                        };
                        let col = if snap.grounded {
                            egui::Color32::from_rgb(95, 240, 140)
                        } else {
                            egui::Color32::from_rgb(255, 195, 72)
                        };
                        ui.colored_label(col, status);
                        ui.label(tf("inspector.character_controller.speed_horizontal_speed_m_s", &[("horizontal_speed", &format!("{:.2}", snap.horizontal_speed))]) /* Speed: {horizontal_speed} m/s */);
                    });
                    ui.small(tf("inspector.character_controller.vel_x_y_z_ground", &[("x", &format!("{:.2}", snap.velocity[0])), ("y", &format!("{:.2}", snap.velocity[1])), ("z", &format!("{:.2}", snap.velocity[2])), ("ground_entity", &format!("{:?}", snap.ground_entity))]) /* Vel: ({x}, {y}, {z}) | Ground: {ground_entity} */);
                });
                ui.add_space(4.0);
            }
        }

        ui.add_enabled_ui(!is_playing, |ui| {
            discrete_changed |= ui.checkbox(&mut cc.enabled, t("common.enabled") /* Enabled */).changed();
            let kcc_mode_lbl = |m: CharacterControlMode| -> &'static str {
                match m {
                    CharacterControlMode::PlayerInput => {
                        t("inspector.character_controller.playerinput_wasd_space") /* PlayerInput (WASD/Space) */
                    }
                    CharacterControlMode::NavAgent => {
                        t("inspector.character_controller.navagent_ai_pathing") /* NavAgent (AI Pathing) */
                    }
                    CharacterControlMode::ScriptOnly => {
                        t("inspector.character_controller.scriptonly_luau") /* ScriptOnly (Luau) */
                    }
                }
            };
            ui.horizontal(|ui| {
                ui.label(t("inspector.character_controller.mode") /* Mode: */);
                egui::ComboBox::from_id_salt(("kcc_mode", id.0))
                    .selected_text(kcc_mode_lbl(cc.control_mode))
                    .show_ui(ui, |ui| {
                        for m in [
                            CharacterControlMode::PlayerInput,
                            CharacterControlMode::NavAgent,
                            CharacterControlMode::ScriptOnly,
                        ] {
                            if ui.selectable_label(cc.control_mode == m, kcc_mode_lbl(m)).clicked()
                                && cc.control_mode != m
                            {
                                cc.control_mode = m;
                                discrete_changed = true;
                            }
                        }
                    });
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.character_controller.capsule_r_h") /* Capsule R/H: */);
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut cc.radius).speed(0.01).range(0.08..=3.0))
                    .changed();
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut cc.height).speed(0.02).range(0.3..=8.0))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.character_controller.speed_sprint") /* Speed / Sprint: */);
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut cc.move_speed).speed(0.1).range(0.1..=30.0))
                    .changed();
                continuous_changed |= ui
                    .add(
                        egui::DragValue::new(&mut cc.sprint_multiplier)
                            .speed(0.05)
                            .range(1.0..=3.5),
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.character_controller.jump_gravity") /* Jump / Gravity: */);
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut cc.jump_speed).speed(0.1).range(0.0..=30.0))
                    .changed();
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut cc.gravity).speed(0.2).range(0.0..=80.0))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.character_controller.slope_step") /* Slope° / Step: */);
                continuous_changed |= ui
                    .add(
                        egui::DragValue::new(&mut cc.max_slope_deg)
                            .speed(0.5)
                            .range(5.0..=80.0),
                    )
                    .changed();
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut cc.step_height).speed(0.01).range(0.0..=1.5))
                    .changed();
            });
            ui.horizontal(|ui| {
                discrete_changed |= ui.checkbox(&mut cc.auto_drive_anim, t("inspector.character_controller.anim_sync") /* Anim Sync */).changed();
                discrete_changed |= ui.checkbox(&mut cc.interact_chemistry, t("inspector.character_controller.chem") /* Chem */).changed();
                discrete_changed |= ui.checkbox(&mut cc.emit_terrain_trails, t("inspector.character_controller.trails") /* Trails */).changed();
            });
        });

        if !is_playing && (continuous_changed || discrete_changed) {
            cc.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("character_controller", &(cc))),
                coalesce_key: if discrete_changed {
                    None
                } else {
                    Some(format!("kcc:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 29. TriggerVolume ───────────────────────────

struct TriggerVolumeInspector;

impl ComponentInspector for TriggerVolumeInspector {
    fn type_id(&self) -> &'static str {
        "trigger_volume"
    }
    fn title(&self) -> &'static str {
        "Trigger Volume (Luau Sensor)"
    }
    fn icon(&self) -> &'static str {
        "🎯"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("trigger_volume")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("trigger_volume", &(TriggerVolumeComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("trigger_volume")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut tv) = bp.get_comp::<TriggerVolumeComp>("trigger_volume") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut continuous_changed = false;
        let mut discrete_changed = false;

        if is_playing {
            if let Some(ref snap) = ui_state.viewport_ctx.trigger_snapshot {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    let active_hit = !snap.overlapping_entities.is_empty();
                    let col = if active_hit {
                        egui::Color32::from_rgb(95, 255, 155)
                    } else {
                        egui::Color32::from_rgb(175, 195, 215)
                    };
                    let exhausted_suffix = if snap.exhausted {
                        t("inspector.trigger_volume.exhausted") /* [EXHAUSTED] */
                    } else {
                        ""
                    };
                    ui.colored_label(
                        col,
                        tf("inspector.trigger_volume.overlapping_overlapping_entities_count_fired", &[("overlapping_entities_count", &snap.overlapping_entities.len()), ("trigger_count", &snap.trigger_count), ("cooldown_remaining", &format!("{:.2}", snap.cooldown_remaining)), ("exhausted_suffix", &exhausted_suffix)]) /* Overlapping: {overlapping_entities_count} | Fired: {trigger_count} | CD: {cooldown_remaining}s{exhausted_suffix} */,
                    );
                });
                ui.add_space(4.0);
            }
        }

        ui.add_enabled_ui(!is_playing, |ui| {
            discrete_changed |= ui.checkbox(&mut tv.enabled, t("common.enabled") /* Enabled */).changed();
            ui.horizontal(|ui| {
                ui.label(t("inspector.trigger_volume.shape") /* Shape: */);
                let cur_lbl = match tv.shape {
                    TriggerShape::Box { .. } => "Box",
                    TriggerShape::Sphere { .. } => "Sphere",
                    TriggerShape::Capsule { .. } => "Capsule",
                    TriggerShape::Cylinder { .. } => "Cylinder",
                };
                let trig_disp = match cur_lbl {
                    "Box" => t("common.box") /* Box */,
                    "Sphere" => t("common.sphere") /* Sphere */,
                    "Capsule" => t("inspector.trigger_volume.capsule") /* Capsule */,
                    _ => t("common.cylinder") /* Cylinder */,
                };
                egui::ComboBox::from_id_salt(("trig_shape", id.0))
                    .selected_text(trig_disp)
                    .show_ui(ui, |ui| {
                        for (lbl, disp, next_shape) in [
                            ("Box", t("common.box") /* Box */, TriggerShape::Box { half_extents: [0.85, 0.75, 0.85] }),
                            ("Sphere", t("common.sphere") /* Sphere */, TriggerShape::Sphere { radius: 1.0 }),
                            ("Capsule", t("inspector.trigger_volume.capsule") /* Capsule */, TriggerShape::Capsule { radius: 0.6, half_height: 0.8 }),
                            ("Cylinder", t("common.cylinder") /* Cylinder */, TriggerShape::Cylinder { radius: 0.85, half_height: 0.75 }),
                        ] {
                            if ui.selectable_label(cur_lbl == lbl, disp).clicked() && cur_lbl != lbl {
                                tv.shape = next_shape;
                                discrete_changed = true;
                            }
                        }
                    });
            });
            match &mut tv.shape {
                TriggerShape::Box { half_extents } => {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.trigger_volume.half_extents") /* Half Extents: */);
                        for c in half_extents.iter_mut() {
                            continuous_changed |= ui
                                .add(egui::DragValue::new(c).speed(0.02).range(0.05..=50.0))
                                .changed();
                        }
                    });
                }
                TriggerShape::Sphere { radius } => {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.trigger_volume.radius") /* Radius: */);
                        continuous_changed |= ui
                            .add(egui::DragValue::new(radius).speed(0.02).range(0.05..=50.0))
                            .changed();
                    });
                }
                TriggerShape::Capsule {
                    radius,
                    half_height,
                } => {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.trigger_volume.radius_halfh") /* Radius / HalfH: */);
                        continuous_changed |= ui
                            .add(egui::DragValue::new(radius).speed(0.02).range(0.05..=50.0))
                            .changed();
                        continuous_changed |= ui
                            .add(egui::DragValue::new(half_height).speed(0.02).range(0.0..=50.0))
                            .changed();
                    });
                }
                TriggerShape::Cylinder {
                    radius,
                    half_height,
                } => {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.trigger_volume.radius_halfh") /* Radius / HalfH: */);
                        continuous_changed |= ui
                            .add(egui::DragValue::new(radius).speed(0.02).range(0.05..=50.0))
                            .changed();
                        continuous_changed |= ui
                            .add(egui::DragValue::new(half_height).speed(0.02).range(0.05..=50.0))
                            .changed();
                    });
                }
            }
            ui.horizontal(|ui| {
                discrete_changed |= ui.checkbox(&mut tv.one_shot, t("inspector.trigger_volume.one_shot") /* One-Shot */).changed();
                discrete_changed |= ui.checkbox(&mut tv.detect_all_entities, t("inspector.trigger_volume.detect_all") /* Detect All */).changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.trigger_volume.cooldown_s") /* Cooldown (s): */);
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut tv.cooldown).speed(0.05).range(0.0..=300.0))
                    .changed();
            });
            let filter_tags_disp = if tv.filter_tags.is_empty() {
                t("inspector.trigger_volume.any_dynamic_actor") /* (any dynamic actor) */.to_string()
            } else {
                tv.filter_tags.join(", ")
            };
            ui.small(tf("inspector.trigger_volume.filter_tags_filter_tags_disp", &[("filter_tags_disp", &filter_tags_disp)]) /* Filter Tags: {filter_tags_disp} (dispatches Luau on_trigger_enter/stay/exit) */);
        });

        if !is_playing && (continuous_changed || discrete_changed) {
            tv.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("trigger_volume", &(tv))),
                coalesce_key: if discrete_changed {
                    None
                } else {
                    Some(format!("trigger:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 30. NavGrid ───────────────────────────

struct NavGridInspector;

impl ComponentInspector for NavGridInspector {
    fn type_id(&self) -> &'static str {
        "nav_grid"
    }
    fn title(&self) -> &'static str {
        "NavGrid (2.5D Layered)"
    }
    fn icon(&self) -> &'static str {
        "🧭"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("nav_grid")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("nav_grid", &(NavGridComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("nav_grid")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut ng) = bp.get_comp::<NavGridComp>("nav_grid") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut continuous_changed = false;
        let mut discrete_changed = false;

        ui.horizontal(|ui| {
            if ui
                .small_button(t("inspector.nav_grid.bake_navgrid") /* 🧭 Bake NavGrid */)
                .on_hover_text(t("inspector.nav_grid.bake_2_5d_layered_walkable") /* Bake 2.5D layered walkable spans from Terrain + SDF + Destructible Voxels */)
                .clicked()
            {
                ui_state.pending_extra_commands.push((
                    EngineCommand::NavBake {
                        entity: Some(id),
                        edit_persistent: !is_playing,
                    },
                    None,
                ));
            }
            if let Some(ref snap) = ui_state.viewport_ctx.nav_grid_snapshot {
                ui.small(tf("inspector.nav_grid.width_depth_walkable_spans_spans", &[("width", &snap.width), ("depth", &snap.depth), ("walkable_spans", &snap.walkable_spans), ("generation", &snap.generation)]) /* {width}×{depth} | {walkable_spans} spans | gen #{generation} */);
            }
        });

        ui.add_enabled_ui(!is_playing, |ui| {
            ui.horizontal(|ui| {
                discrete_changed |= ui.checkbox(&mut ng.enabled, t("common.enabled") /* Enabled */).changed();
                discrete_changed |= ui
                    .checkbox(&mut ng.auto_bake_on_play, t("inspector.nav_grid.auto_bake_on_play") /* Auto-Bake on Play */)
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.nav_grid.bounds_min_xz") /* Bounds Min XZ: */);
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut ng.bounds_min[0]).speed(0.1))
                    .changed();
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut ng.bounds_min[1]).speed(0.1))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.nav_grid.bounds_max_xz") /* Bounds Max XZ: */);
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut ng.bounds_max[0]).speed(0.1))
                    .changed();
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut ng.bounds_max[1]).speed(0.1))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.nav_grid.cell_agent_r") /* Cell / Agent R: */);
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut ng.cell_size).speed(0.02).range(0.15..=4.0))
                    .changed();
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut ng.agent_radius).speed(0.02).range(0.1..=2.0))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.nav_grid.step_slope_hazard") /* Step / Slope° / Hazard: */);
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut ng.max_step_height).speed(0.02).range(0.05..=2.0))
                    .changed();
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut ng.max_slope_deg).speed(0.5).range(10.0..=75.0))
                    .changed();
                continuous_changed |= ui
                    .add(
                        egui::DragValue::new(&mut ng.hazard_cost_weight)
                            .speed(0.2)
                            .range(0.0..=50.0),
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.small(tf("inspector.nav_grid.off_mesh_links_off_mesh", &[("off_mesh_links_count", &ng.off_mesh_links.len())]) /* Off-Mesh Links: {off_mesh_links_count}/64 */);
                if ui
                    .add_enabled(
                        ng.off_mesh_links.len() < 64,
                        egui::Button::new(t("inspector.nav_grid.jump_link") /* + Jump Link */).small(),
                    )
                    .clicked()
                {
                    ng.off_mesh_links.push(OffMeshLink {
                        start: [0.0, 0.0, 0.0],
                        end: [2.0, 1.0, 0.0],
                        bidirectional: true,
                        cost_mult: 1.3,
                    });
                    discrete_changed = true;
                }
            });
        });

        if !is_playing && (continuous_changed || discrete_changed) {
            ng.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("nav_grid", &(ng))),
                coalesce_key: if discrete_changed {
                    None
                } else {
                    Some(format!("nav_grid:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 31. NavAgent ───────────────────────────

struct NavAgentInspector;

impl ComponentInspector for NavAgentInspector {
    fn type_id(&self) -> &'static str {
        "nav_agent"
    }
    fn title(&self) -> &'static str {
        "NavAgent (AI Pathing + RVO)"
    }
    fn icon(&self) -> &'static str {
        "🤖"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("nav_agent")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("nav_agent", &(NavAgentComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("nav_agent")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut na) = bp.get_comp::<NavAgentComp>("nav_agent") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        let mut continuous_changed = false;
        let mut discrete_changed = false;

        if is_playing {
            if let Some(ref snap) = ui_state.viewport_ctx.nav_agent_snapshot {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    let status_str = match snap.status {
                        NavPathStatus::Idle => t("inspector.nav_agent.idle") /* IDLE */,
                        NavPathStatus::Moving => t("inspector.nav_agent.moving") /* MOVING */,
                        NavPathStatus::Arrived => t("inspector.nav_agent.arrived") /* ARRIVED */,
                        NavPathStatus::Unreachable => t("inspector.nav_agent.unreachable") /* UNREACHABLE */,
                    };
                    ui.small(tf("inspector.nav_agent.status_status_str_remaining_wps", &[("status_str", &status_str), ("remaining_waypoints", &snap.remaining_waypoints), ("patrol_index", &snap.patrol_index)]) /* Status: {status_str} | Remaining WPs: {remaining_waypoints} | Patrol #{patrol_index} */);
                });
                ui.add_space(4.0);
            }
        }

        ui.add_enabled_ui(!is_playing, |ui| {
            ui.horizontal(|ui| {
                discrete_changed |= ui.checkbox(&mut na.enabled, t("common.enabled") /* Enabled */).changed();
                discrete_changed |= ui.checkbox(&mut na.avoid_hazards, t("inspector.nav_agent.avoid_hazards") /* Avoid Hazards */).changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.nav_agent.goal") /* Goal: */);
                let cur_goal = match na.goal {
                    NavGoal::Idle => "Idle",
                    NavGoal::Point { .. } => "Point",
                    NavGoal::FollowEntity { .. } => "FollowEntity",
                    NavGoal::Patrol { .. } => "Patrol",
                    NavGoal::FollowSpline { .. } => "FollowSpline",
                };
                let goal_disp = match cur_goal {
                    "Idle" => t("inspector.nav_agent.idle_2") /* Idle */,
                    "Point" => t("inspector.nav_agent.point") /* Point */,
                    "FollowEntity" => t("inspector.nav_agent.followentity") /* FollowEntity */,
                    "Patrol" => t("inspector.nav_agent.patrol") /* Patrol */,
                    _ => t("inspector.nav_agent.followspline") /* FollowSpline */,
                };
                egui::ComboBox::from_id_salt(("nav_agent_goal", id.0))
                    .selected_text(goal_disp)
                    .show_ui(ui, |ui| {
                        for (lbl, disp, g) in [
                            ("Idle", t("inspector.nav_agent.idle_2") /* Idle */, NavGoal::Idle),
                            ("Point", t("inspector.nav_agent.point") /* Point */, NavGoal::Point { pos: [0.0, 0.0, 0.0] }),
                            (
                                "FollowEntity",
                                t("inspector.nav_agent.followentity") /* FollowEntity */,
                                NavGoal::FollowEntity {
                                    target_entity: 1,
                                    repath_distance: 0.65,
                                },
                            ),
                            (
                                "Patrol",
                                t("inspector.nav_agent.patrol") /* Patrol */,
                                NavGoal::Patrol {
                                    waypoints: vec![[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                                    loop_patrol: true,
                                    wait_seconds: 0.5,
                                },
                            ),
                            (
                                "FollowSpline",
                                t("inspector.nav_agent.followspline") /* FollowSpline */,
                                NavGoal::FollowSpline {
                                    spline_entity: 1,
                                    loop_spline: true,
                                    lookahead_dist: 1.2,
                                },
                            ),
                        ] {
                            if ui.selectable_label(cur_goal == lbl, disp).clicked()
                                && cur_goal != lbl
                            {
                                na.goal = g;
                                discrete_changed = true;
                            }
                        }
                    });
            });
            match &mut na.goal {
                NavGoal::Idle => {}
                NavGoal::Point { pos } => {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.nav_agent.target") /* Target: */);
                        continuous_changed |= drag_vec3(ui, pos, 0.05);
                    });
                }
                NavGoal::FollowEntity {
                    target_entity,
                    repath_distance,
                } => {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.nav_agent.target_id_repath") /* Target ID / Repath: */);
                        continuous_changed |= ui
                            .add(egui::DragValue::new(target_entity).speed(1.0))
                            .changed();
                        continuous_changed |= ui
                            .add(
                                egui::DragValue::new(repath_distance)
                                    .speed(0.05)
                                    .range(0.1..=20.0),
                            )
                            .changed();
                    });
                }
                NavGoal::Patrol {
                    waypoints,
                    loop_patrol,
                    wait_seconds,
                } => {
                    ui.horizontal(|ui| {
                        discrete_changed |= ui.checkbox(loop_patrol, t("common.loop") /* Loop */).changed();
                        ui.label(t("inspector.nav_agent.wait") /* Wait: */);
                        continuous_changed |= ui
                            .add(egui::DragValue::new(wait_seconds).speed(0.05).range(0.0..=30.0))
                            .changed();
                        if ui.small_button(t("inspector.nav_agent.wp") /* + WP */).clicked() && waypoints.len() < 256 {
                            waypoints.push([0.0, 0.0, 0.0]);
                            discrete_changed = true;
                        }
                    });
                    let mut rm_idx: Option<usize> = None;
                    for (idx, wp) in waypoints.iter_mut().enumerate() {
                        ui.horizontal(|ui| {
                            ui.small(format!("#{idx}"));
                            continuous_changed |= drag_vec3(ui, wp, 0.05);
                            if ui.small_button("×").clicked() {
                                rm_idx = Some(idx);
                            }
                        });
                    }
                    if let Some(i) = rm_idx {
                        waypoints.remove(i);
                        discrete_changed = true;
                    }
                }
                NavGoal::FollowSpline {
                    spline_entity,
                    loop_spline,
                    lookahead_dist,
                } => {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.nav_agent.spline_id_lookahead") /* Spline ID / Lookahead: */);
                        continuous_changed |= ui
                            .add(egui::DragValue::new(spline_entity).speed(1.0))
                            .changed();
                        continuous_changed |= ui
                            .add(
                                egui::DragValue::new(lookahead_dist)
                                    .speed(0.05)
                                    .range(0.2..=20.0),
                            )
                            .changed();
                        discrete_changed |= ui.checkbox(loop_spline, t("common.loop") /* Loop */).changed();
                    });
                }
            }
            ui.horizontal(|ui| {
                ui.label(t("inspector.nav_agent.speed_stop_dist") /* Speed / Stop Dist: */);
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut na.speed).speed(0.1).range(0.1..=25.0))
                    .changed();
                continuous_changed |= ui
                    .add(
                        egui::DragValue::new(&mut na.stopping_distance)
                            .speed(0.02)
                            .range(0.05..=5.0),
                    )
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.nav_agent.rvo_rad_str") /* RVO Rad / Str: */);
                continuous_changed |= ui
                    .add(
                        egui::DragValue::new(&mut na.avoidance_radius)
                            .speed(0.02)
                            .range(0.1..=4.0),
                    )
                    .changed();
                continuous_changed |= ui
                    .add(
                        egui::DragValue::new(&mut na.avoidance_strength)
                            .speed(0.05)
                            .range(0.0..=4.0),
                    )
                    .changed();
            });
        });

        if !is_playing && (continuous_changed || discrete_changed) {
            na.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("nav_agent", &(na))),
                coalesce_key: if discrete_changed {
                    None
                } else {
                    Some(format!("nav_agent:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 32. Audio Listener ───────────────────────────

struct AudioListenerInspector;

impl ComponentInspector for AudioListenerInspector {
    fn type_id(&self) -> &'static str {
        "audio_listener"
    }
    fn title(&self) -> &'static str {
        "Audio Listener (3D)"
    }
    fn icon(&self) -> &'static str {
        "👂"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("audio_listener")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("audio_listener", &(AudioListenerComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("audio_listener")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut al) = bp.get_comp::<AudioListenerComp>("audio_listener") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        if let Some(ref rt) = ui_state.viewport_ctx.audio_listener_rt {
            let room_disp = rt
                .active_room_entity
                .map(|r| format!("#{r}"))
                .unwrap_or_else(|| t("inspector.audio_listener.outdoor") /* Outdoor */.to_string());
            let wwise_disp = if rt.registered_in_wwise {
                t("inspector.audio_listener.reg") /* Reg */
            } else {
                "-"
            };
            ui.small(tf("inspector.audio_listener.room_room_disp_vel_x", &[("room_disp", &room_disp), ("x", &format!("{:.2}", rt.velocity[0])), ("y", &format!("{:.2}", rt.velocity[1])), ("z", &format!("{:.2}", rt.velocity[2])), ("wwise_disp", &wwise_disp)]) /* Room: {room_disp} | Vel: ({x}, {y}, {z}) | Wwise: {wwise_disp} */);
        }

        let mut continuous_changed = false;
        let mut discrete_changed = false;
        ui.add_enabled_ui(!is_playing, |ui| {
            ui.horizontal(|ui| {
                discrete_changed |= ui.checkbox(&mut al.enabled, t("common.enabled") /* Enabled */).changed();
                discrete_changed |= ui.checkbox(&mut al.is_primary, t("inspector.audio_listener.primary") /* Primary */).changed();
                discrete_changed |= ui
                    .checkbox(&mut al.doppler_tracking, t("inspector.audio_listener.doppler") /* Doppler */)
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.audio_listener.gain_db") /* Gain (dB): */);
                continuous_changed |= ui
                    .add(egui::Slider::new(&mut al.gain_db, -40.0..=12.0))
                    .changed();
            });
        });

        if !is_playing && (continuous_changed || discrete_changed) {
            al.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("audio_listener", &(al))),
                coalesce_key: if discrete_changed {
                    None
                } else {
                    Some(format!("audio_listener:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 33. Audio Source ───────────────────────────

struct AudioSourceInspector;

impl ComponentInspector for AudioSourceInspector {
    fn type_id(&self) -> &'static str {
        "audio_source"
    }
    fn title(&self) -> &'static str {
        "Audio Source (Godot / Wwise)"
    }
    fn icon(&self) -> &'static str {
        "🔊"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("audio_source")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("audio_source", &(AudioSourceComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("audio_source")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut src) = bp.get_comp::<AudioSourceComp>("audio_source") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;

        // Live Play telemetry + 1-click Test Play / Stop (works in Edit & Play!)
        ui.horizontal(|ui| {
            let preview_ev = src
                .wwise_event
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| default_event_for_stream(&src.stream).to_string());
            if ui
                .button(t("inspector.audio_source.test_play") /* ▶ Test Play */)
                .on_hover_text(tf("inspector.audio_source.post_preview_ev_this_entity", &[("preview_ev", &preview_ev)]) /* Post '{preview_ev}' at this entity's 3D position */)
                .clicked()
            {
                ui_state.pending_extra_commands.push((
                    EngineCommand::AudioPostEvent {
                        event: preview_ev,
                        entity: Some(id),
                        pos: world_pos.map(|p| p.to_array()),
                    },
                    None,
                ));
            }
            if ui.button(t("inspector.audio_source.stop_all") /* ⏹ Stop All */).clicked() {
                ui_state
                    .pending_extra_commands
                    .push((EngineCommand::AudioStopAll, None));
            }
            if let Some(ref rt) = ui_state.viewport_ctx.audio_source_rt {
                let obs = rt.current_obstruction;
                let occ = rt.current_occlusion;
                let col = if obs > 0.35 || occ > 0.35 {
                    egui::Color32::from_rgb(255, 178, 72)
                } else if rt.is_playing {
                    egui::Color32::from_rgb(88, 240, 152)
                } else {
                    egui::Color32::from_rgb(155, 162, 178)
                };
                let rm = rt
                    .current_room_entity
                    .map(|r| format!("#{r}"))
                    .unwrap_or_else(|| "-".to_string());
                let play_state = if rt.is_playing {
                    t("inspector.audio_source.live") /* LIVE */
                } else {
                    t("inspector.audio_source.idle") /* IDLE */
                };
                ui.colored_label(
                    col,
                    tf("inspector.audio_source.play_state_obs_obs_occ", &[("play_state", &play_state), ("obs", &format!("{:.2}", obs)), ("occ", &format!("{:.2}", occ)), ("rm", &rm)]) /* {play_state} | Obs:{obs} Occ:{occ} Rm:{rm} */,
                );
            }
        });

        let mut continuous_changed = false;
        let mut discrete_changed = false;
        ui.add_enabled_ui(!is_playing, |ui| {
            ui.horizontal(|ui| {
                discrete_changed |= ui.checkbox(&mut src.enabled, t("common.enabled") /* Enabled */).changed();
                discrete_changed |= ui.checkbox(&mut src.is_3d, "3D").changed();
                discrete_changed |= ui.checkbox(&mut src.looping, t("common.loop") /* Loop */).changed();
                discrete_changed |= ui.checkbox(&mut src.play_on_start, t("inspector.audio_source.autoplay") /* Autoplay */).changed();
            });

            // Stream source kind
            let stream_kind = match &src.stream {
                AudioStreamSource::Procedural { .. } => "Procedural Synth",
                AudioStreamSource::File { .. } => "Audio File (symphonia)",
                AudioStreamSource::Randomizer { .. } => "Randomizer",
            };
            let stream_disp = match stream_kind {
                "Procedural Synth" => t("inspector.audio_source.procedural_synth") /* Procedural Synth */,
                "Audio File (symphonia)" => t("inspector.audio_source.audio_file_symphonia") /* Audio File (symphonia) */,
                _ => t("inspector.audio_source.randomizer") /* Randomizer */,
            };
            ui.horizontal(|ui| {
                ui.label(t("inspector.audio_source.stream") /* Stream: */);
                egui::ComboBox::from_id_salt(("audio_src_stream_kind", id.0))
                    .selected_text(stream_disp)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(
                                stream_kind == "Procedural Synth",
                                t("inspector.audio_source.procedural_synth") /* Procedural Synth */,
                            )
                            .clicked()
                            && stream_kind != "Procedural Synth"
                        {
                            src.stream = AudioStreamSource::Procedural {
                                preset: SynthPreset::BellToll,
                            };
                            discrete_changed = true;
                        }
                        if ui
                            .selectable_label(
                                stream_kind == "Audio File (symphonia)",
                                t("inspector.audio_source.audio_file_symphonia") /* Audio File (symphonia) */,
                            )
                            .clicked()
                            && stream_kind != "Audio File (symphonia)"
                        {
                            src.stream = AudioStreamSource::File { uri: String::new() };
                            discrete_changed = true;
                        }
                        if ui
                            .selectable_label(
                                stream_kind == "Randomizer",
                                t("inspector.audio_source.randomizer") /* Randomizer */,
                            )
                            .clicked()
                            && stream_kind != "Randomizer"
                        {
                            src.stream = AudioStreamSource::Randomizer {
                                variants: vec![AudioStreamSource::Procedural {
                                    preset: SynthPreset::FootstepStone,
                                }],
                                pitch_jitter: 0.1,
                                volume_jitter_db: 1.5,
                            };
                            discrete_changed = true;
                        }
                    });
            });

            match &mut src.stream {
                AudioStreamSource::Procedural { preset } => {
                    ui.horizontal(|ui| {
                        ui.label(t("common.preset") /* Preset: */);
                        egui::ComboBox::from_id_salt(("audio_src_synth", id.0))
                            .selected_text(preset.label())
                            .show_ui(ui, |ui| {
                                for p in SynthPreset::ALL {
                                    discrete_changed |=
                                        ui.selectable_value(preset, p, p.label()).changed();
                                }
                            });
                    });
                }
                AudioStreamSource::File { uri } => {
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::TextEdit::singleline(uri)
                                    .desired_width(150.0)
                                    .hint_text("path/to/sound.wav|.ogg|.mp3|.flac"),
                            )
                            .changed()
                        {
                            continuous_changed = true;
                        }
                        if ui.small_button("📂...").clicked() {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter(t("inspector.audio_source.audio_files") /* Audio Files */, &["wav", "ogg", "mp3", "flac", "m4a"])
                                .pick_file()
                            {
                                *uri = p.display().to_string();
                                discrete_changed = true;
                            }
                        }
                    });
                }
                AudioStreamSource::Randomizer {
                    variants,
                    pitch_jitter,
                    volume_jitter_db,
                } => {
                    ui.horizontal(|ui| {
                        ui.small(tf("inspector.audio_source.variants_count_variants", &[("variants_count", &variants.len())]) /* {variants_count} variants */);
                        ui.label(t("inspector.audio_source.pitch") /* Pitch ± */);
                        continuous_changed |= ui
                            .add(egui::DragValue::new(pitch_jitter).speed(0.01).range(0.0..=0.5))
                            .changed();
                        ui.label("dB ±");
                        continuous_changed |= ui
                            .add(
                                egui::DragValue::new(volume_jitter_db)
                                    .speed(0.1)
                                    .range(0.0..=12.0),
                            )
                            .changed();
                    });
                }
            }

            // Bus & Gain / Pitch
            ui.horizontal(|ui| {
                ui.label(t("inspector.audio_source.bus") /* Bus: */);
                egui::ComboBox::from_id_salt(("audio_src_bus", id.0))
                    .width(86.0)
                    .selected_text(&src.bus)
                    .show_ui(ui, |ui| {
                        for b in ["Master", "SFX", "Music", "Ambient", "UI", "Voice"] {
                            if ui.selectable_label(src.bus.eq_ignore_ascii_case(b), b).clicked() {
                                src.bus = b.to_string();
                                discrete_changed = true;
                            }
                        }
                    });
                ui.label(t("inspector.audio_source.vol_db") /* Vol dB: */);
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut src.volume_db).speed(0.25).range(-60.0..=12.0))
                    .changed();
                ui.label(t("inspector.audio_source.pitch_2") /* Pitch: */);
                continuous_changed |= ui
                    .add(egui::DragValue::new(&mut src.pitch_scale).speed(0.02).range(0.2..=3.0))
                    .changed();
            });

            if src.is_3d {
                egui::CollapsingHeader::new(t("inspector.audio_source.n_3d_spatial_obstruction") /* 3D Spatial & Obstruction */)
                    .id_salt(("audio_src_3d", id.0))
                    .default_open(false)
                    .show(ui, |ui| {
                        let atten_lbl = |a: AttenuationModel| -> &'static str {
                            match a {
                                AttenuationModel::InverseDistance => t("inspector.audio_source.inversedistance") /* InverseDistance */,
                                AttenuationModel::InverseSquare => t("inspector.audio_source.inversesquare") /* InverseSquare */,
                                AttenuationModel::Logarithmic => t("inspector.audio_source.logarithmic") /* Logarithmic */,
                                AttenuationModel::Linear => t("inspector.audio_source.linear") /* Linear */,
                                AttenuationModel::Disabled => t("inspector.audio_source.disabled") /* Disabled */,
                            }
                        };
                        ui.horizontal(|ui| {
                            ui.label(t("inspector.audio_source.rolloff") /* Rolloff: */);
                            egui::ComboBox::from_id_salt(("audio_src_atten", id.0))
                                .selected_text(atten_lbl(src.attenuation))
                                .show_ui(ui, |ui| {
                                    for a in [
                                        AttenuationModel::InverseDistance,
                                        AttenuationModel::InverseSquare,
                                        AttenuationModel::Logarithmic,
                                        AttenuationModel::Linear,
                                        AttenuationModel::Disabled,
                                    ] {
                                        discrete_changed |= ui
                                            .selectable_value(
                                                &mut src.attenuation,
                                                a,
                                                atten_lbl(a),
                                            )
                                            .changed();
                                    }
                                });
                        });
                        ui.horizontal(|ui| {
                            ui.label(t("inspector.audio_source.min_max_dist") /* Min / Max Dist: */);
                            continuous_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut src.min_distance)
                                        .speed(0.1)
                                        .range(0.1..=200.0),
                                )
                                .changed();
                            continuous_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut src.max_distance)
                                        .speed(0.25)
                                        .range(0.5..=500.0),
                                )
                                .changed();
                        });
                        ui.horizontal(|ui| {
                            ui.label(t("inspector.audio_source.cone_in_out") /* Cone In / Out: */);
                            continuous_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut src.cone_inner_deg)
                                        .speed(2.0)
                                        .range(10.0..=360.0),
                                )
                                .changed();
                            continuous_changed |= ui
                                .add(
                                    egui::DragValue::new(&mut src.cone_outer_deg)
                                        .speed(2.0)
                                        .range(10.0..=360.0),
                                )
                                .changed();
                        });
                        ui.horizontal(|ui| {
                            discrete_changed |= ui
                                .checkbox(&mut src.enable_obstruction, t("inspector.audio_source.n_3_source_obstruction") /* 3-Source Obstruction */)
                                .changed();
                            discrete_changed |= ui
                                .checkbox(&mut src.enable_spatial_audio, "Wwise SpatialAudio")
                                .changed();
                        });
                        ui.horizontal(|ui| {
                            ui.label(t("inspector.audio_source.doppler") /* Doppler: */);
                            continuous_changed |= ui
                                .add(egui::Slider::new(&mut src.doppler_factor, 0.0..=2.0))
                                .changed();
                        });
                    });
            }

            // Wwise Event / Stop Event / AuxBus / Switches / RTPCs
            egui::CollapsingHeader::new(t("inspector.audio_source.wwise_middleware_bindings") /* Wwise Middleware Bindings */)
                .id_salt(("audio_src_wwise", id.0))
                .default_open(true)
                .show(ui, |ui| {
                    let mut ev_str = src.wwise_event.clone().unwrap_or_default();
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.audio_source.event") /* Event: */);
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut ev_str)
                                    .desired_width(120.0)
                                    .hint_text("Play_..."),
                            )
                            .changed()
                        {
                            src.wwise_event = if ev_str.trim().is_empty() {
                                None
                            } else {
                                Some(ev_str.clone())
                            };
                            continuous_changed = true;
                        }
                        egui::ComboBox::from_id_salt(("audio_src_ev_pick", id.0))
                            .width(24.0)
                            .selected_text("▾")
                            .show_ui(ui, |ui| {
                                if ui.selectable_label(src.wwise_event.is_none(), t("inspector.audio_source.none") /* (None) */).clicked() {
                                    src.wwise_event = None;
                                    discrete_changed = true;
                                }
                                for known in &ui_state.viewport_ctx.audio_known_events {
                                    if ui
                                        .selectable_label(
                                            src.wwise_event.as_deref() == Some(known.as_str()),
                                            known,
                                        )
                                        .clicked()
                                    {
                                        src.wwise_event = Some(known.clone());
                                        discrete_changed = true;
                                    }
                                }
                            });
                    });
                    let mut stop_str = src.wwise_stop_event.clone().unwrap_or_default();
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.audio_source.stop_event") /* Stop Event: */);
                        if ui
                            .add(
                                egui::TextEdit::singleline(&mut stop_str)
                                    .desired_width(120.0)
                                    .hint_text("Stop_..."),
                            )
                            .changed()
                        {
                            src.wwise_stop_event = if stop_str.trim().is_empty() {
                                None
                            } else {
                                Some(stop_str)
                            };
                            continuous_changed = true;
                        }
                    });
                    // Switches list + quick add
                    if !src.wwise_switches.is_empty() {
                        let mut rm_sw: Option<String> = None;
                        for (g, st) in &src.wwise_switches {
                            ui.horizontal(|ui| {
                                ui.small(tf("inspector.audio_source.switch_g_st", &[("g", &g), ("st", &st)]) /* Switch: {g} = {st} */);
                                if ui.small_button("×").clicked() {
                                    rm_sw = Some(g.clone());
                                }
                            });
                        }
                        if let Some(k) = rm_sw {
                            src.wwise_switches.remove(&k);
                            discrete_changed = true;
                        }
                    }
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut ui_state.audio_new_sw_group)
                                .desired_width(68.0)
                                .hint_text(t("inspector.audio_source.group") /* Group */),
                        );
                        ui.add(
                            egui::TextEdit::singleline(&mut ui_state.audio_new_sw_state)
                                .desired_width(68.0)
                                .hint_text(t("inspector.audio_source.state") /* State */),
                        );
                        if ui.small_button(t("inspector.audio_source.sw") /* + Sw */).clicked()
                            && !ui_state.audio_new_sw_group.trim().is_empty()
                            && !ui_state.audio_new_sw_state.trim().is_empty()
                        {
                            src.wwise_switches.insert(
                                ui_state.audio_new_sw_group.trim().to_string(),
                                ui_state.audio_new_sw_state.trim().to_string(),
                            );
                            ui_state.audio_new_sw_group.clear();
                            ui_state.audio_new_sw_state.clear();
                            discrete_changed = true;
                        }
                    });
                    // Per-object Wwise RTPCs list + quick add
                    if !src.wwise_rtpcs.is_empty() {
                        let mut rm_rtpc: Option<String> = None;
                        for (k, v) in src.wwise_rtpcs.iter_mut() {
                            ui.horizontal(|ui| {
                                ui.small(format!("RTPC: {k}"));
                                if !v.is_finite() {
                                    *v = 0.0;
                                }
                                continuous_changed |= ui
                                    .add(egui::DragValue::new(v).speed(0.05).range(-1000.0..=1000.0))
                                    .changed();
                                if ui.small_button("×").clicked() {
                                    rm_rtpc = Some(k.clone());
                                }
                            });
                        }
                        if let Some(k) = rm_rtpc {
                            src.wwise_rtpcs.remove(&k);
                            discrete_changed = true;
                        }
                    }
                    if !ui_state.audio_new_rtpc_val.is_finite() {
                        ui_state.audio_new_rtpc_val = 0.0;
                    }
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(&mut ui_state.audio_new_rtpc_name)
                                .desired_width(82.0)
                                .hint_text(t("inspector.audio_source.rtpc_name") /* RTPC name */),
                        );
                        ui.add(
                            egui::DragValue::new(&mut ui_state.audio_new_rtpc_val)
                                .speed(0.05)
                                .range(-1000.0..=1000.0),
                        );
                        if ui.small_button("+ RTPC").clicked()
                            && !ui_state.audio_new_rtpc_name.trim().is_empty()
                        {
                            src.wwise_rtpcs.insert(
                                ui_state.audio_new_rtpc_name.trim().to_string(),
                                ui_state.audio_new_rtpc_val,
                            );
                            ui_state.audio_new_rtpc_name.clear();
                            ui_state.audio_new_rtpc_val = 0.0;
                            discrete_changed = true;
                        }
                    });
                });
        });

        if !is_playing && (continuous_changed || discrete_changed) {
            src.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("audio_source", &(src))),
                coalesce_key: if discrete_changed {
                    None
                } else {
                    Some(format!("audio_source:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

fn default_event_for_stream(stream: &AudioStreamSource) -> &'static str {
    match stream {
        AudioStreamSource::Procedural { preset } => match preset {
            SynthPreset::FootstepStone
            | SynthPreset::FootstepWood
            | SynthPreset::FootstepWater
            | SynthPreset::FootstepIce => "Play_Footstep",
            SynthPreset::SwordSlash => "Play_SwordSlash",
            SynthPreset::FireballExplosion => "Play_Fireball",
            SynthPreset::FrostChime => "Play_FrostNova",
            SynthPreset::LightningZap => "Play_Lightning",
            SynthPreset::HealShrineChord => "Play_HealShrine",
            SynthPreset::GateRumble => "Play_GateOpen",
            SynthPreset::AmbientWindLoop => "Play_Wind_Loop",
            SynthPreset::AmbientFountainLoop => "Play_Fountain_Loop",
            SynthPreset::CampfireCrackleLoop => "Play_Campfire_Loop",
            SynthPreset::BellToll => "Play_Bell_Toll",
        },
        AudioStreamSource::Randomizer { variants, .. } => variants
            .first()
            .map(default_event_for_stream)
            .unwrap_or("Play_Bell_Toll"),
        AudioStreamSource::File { .. } => "Play_Bell_Toll",
    }
}

// ─────────────────────────── 34. Audio Room & Portal ───────────────────────────

struct AudioRoomInspector;

impl ComponentInspector for AudioRoomInspector {
    fn type_id(&self) -> &'static str {
        "audio_room"
    }
    fn title(&self) -> &'static str {
        "Audio Room & Portal"
    }
    fn icon(&self) -> &'static str {
        "🏛"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("audio_room")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("audio_room", &(AudioRoomComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("audio_room")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut room) = bp.get_comp::<AudioRoomComp>("audio_room") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        if let Some(ref rt) = ui_state.viewport_ctx.audio_room_rt {
            let portal_lbl = if !room.portal_enabled {
                t("inspector.audio_room.no_portal") /* No Portal */
            } else if rt.effective_portal_opening >= 0.5 {
                t("inspector.audio_room.portal_open") /* Portal OPEN */
            } else {
                t("inspector.audio_room.portal_closed") /* Portal CLOSED */
            };
            ui.small(tf("inspector.audio_room.occupants_occupant_count_portal_lbl", &[("occupant_count", &rt.occupant_count), ("portal_lbl", &portal_lbl), ("effective_portal_ope", &format!("{:.2}", rt.effective_portal_opening))]) /* Occupants: {occupant_count} | {portal_lbl} ({effective_portal_ope}) */);
        }

        let mut continuous_changed = false;
        let mut discrete_changed = false;
        ui.add_enabled_ui(!is_playing, |ui| {
            ui.horizontal(|ui| {
                discrete_changed |= ui.checkbox(&mut room.enabled, t("common.enabled") /* Enabled */).changed();
                ui.label(t("inspector.audio_room.priority") /* Priority: */);
                continuous_changed |= ui.add(egui::DragValue::new(&mut room.priority)).changed();
            });

            // Shape selector
            let shape_lbl = match room.shape {
                AudioRoomShape::Box { .. } => "Box",
                AudioRoomShape::Sphere { .. } => "Sphere",
            };
            let shape_disp = if shape_lbl == "Box" {
                t("common.box") /* Box */
            } else {
                t("common.sphere") /* Sphere */
            };
            ui.horizontal(|ui| {
                ui.label(t("inspector.audio_room.shape") /* Shape: */);
                egui::ComboBox::from_id_salt(("audio_room_shape", id.0))
                    .selected_text(shape_disp)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(shape_lbl == "Box", t("common.box") /* Box */)
                            .clicked()
                            && shape_lbl != "Box"
                        {
                            room.shape = AudioRoomShape::Box {
                                half_extents: [4.0, 2.5, 4.0],
                            };
                            discrete_changed = true;
                        }
                        if ui
                            .selectable_label(shape_lbl == "Sphere", t("common.sphere") /* Sphere */)
                            .clicked()
                            && shape_lbl != "Sphere"
                        {
                            room.shape = AudioRoomShape::Sphere { radius: 4.5 };
                            discrete_changed = true;
                        }
                    });
            });
            match &mut room.shape {
                AudioRoomShape::Box { half_extents } => {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.audio_room.half_ext") /* Half Ext: */);
                        continuous_changed |= drag_vec3(ui, half_extents, 0.1);
                    });
                }
                AudioRoomShape::Sphere { radius } => {
                    ui.horizontal(|ui| {
                        ui.label(t("inspector.audio_room.radius") /* Radius: */);
                        continuous_changed |= ui
                            .add(egui::DragValue::new(radius).speed(0.1).range(0.3..=200.0))
                            .changed();
                    });
                }
            }

            // Reverb Preset + Freeverb params
            let reverb_lbl = |p: AudioReverbPreset| -> &'static str {
                match p {
                    AudioReverbPreset::StoneHall => t("inspector.audio_room.stonehall") /* StoneHall */,
                    AudioReverbPreset::Cathedral => t("inspector.audio_room.cathedral") /* Cathedral */,
                    AudioReverbPreset::Cave => t("inspector.audio_room.cave") /* Cave */,
                    AudioReverbPreset::Courtyard => t("inspector.audio_room.courtyard") /* Courtyard */,
                    AudioReverbPreset::SmallRoom => t("inspector.audio_room.smallroom") /* SmallRoom */,
                    AudioReverbPreset::Custom => t("inspector.audio_room.custom") /* Custom */,
                }
            };
            ui.horizontal(|ui| {
                ui.label(t("inspector.audio_room.reverb") /* Reverb: */);
                let prev = room.reverb_preset;
                egui::ComboBox::from_id_salt(("audio_room_preset", id.0))
                    .selected_text(reverb_lbl(room.reverb_preset))
                    .show_ui(ui, |ui| {
                        for p in [
                            AudioReverbPreset::StoneHall,
                            AudioReverbPreset::Cathedral,
                            AudioReverbPreset::Cave,
                            AudioReverbPreset::Courtyard,
                            AudioReverbPreset::SmallRoom,
                            AudioReverbPreset::Custom,
                        ] {
                            ui.selectable_value(&mut room.reverb_preset, p, reverb_lbl(p));
                        }
                    });
                if room.reverb_preset != prev {
                    let (rs, dm, wet) = room.reverb_preset.default_params();
                    room.room_size = rs;
                    room.damping = dm;
                    room.wet_mix = wet;
                    discrete_changed = true;
                }
            });
            continuous_changed |= ui
                .add(egui::Slider::new(&mut room.room_size, 0.05..=0.98).text(t("inspector.audio_room.room_size") /* Room Size */))
                .changed();
            continuous_changed |= ui
                .add(egui::Slider::new(&mut room.damping, 0.0..=0.98).text(t("inspector.audio_room.damping") /* Damping */))
                .changed();
            continuous_changed |= ui
                .add(egui::Slider::new(&mut room.wet_mix, 0.0..=1.0).text(t("inspector.audio_room.wet_mix") /* Wet Mix */))
                .changed();
            continuous_changed |= ui
                .add(egui::Slider::new(&mut room.wall_occlusion, 0.0..=1.0).text(t("inspector.audio_room.wall_occlusion") /* Wall Occlusion */))
                .changed();
            ui.horizontal(|ui| {
                ui.label("Wwise AuxBus:");
                if ui
                    .add(egui::TextEdit::singleline(&mut room.wwise_aux_bus).desired_width(135.0))
                    .changed()
                {
                    continuous_changed = true;
                }
            });

            // Spatial Portal section
            ui.separator();
            discrete_changed |= ui
                .checkbox(&mut room.portal_enabled, t("inspector.audio_room.enable_spatial_portal_akportal") /* Enable Spatial Portal (AkPortal) */)
                .changed();
            if room.portal_enabled {
                ui.horizontal(|ui| {
                    ui.label(t("inspector.audio_room.portal_offset") /* Portal Offset: */);
                    continuous_changed |= drag_vec3(ui, &mut room.portal_local_offset, 0.05);
                });
                ui.horizontal(|ui| {
                    ui.label(t("inspector.audio_room.portal_ext") /* Portal Ext: */);
                    continuous_changed |= drag_vec3(ui, &mut room.portal_half_extents, 0.05);
                });
                continuous_changed |= ui
                    .add(egui::Slider::new(&mut room.portal_opening, 0.0..=1.0).text(t("inspector.audio_room.manual_opening") /* Manual Opening */))
                    .changed();
                let mut door_str = room.portal_linked_door_name.clone().unwrap_or_default();
                ui.horizontal(|ui| {
                    ui.label(t("inspector.audio_room.linked_door") /* Linked Door: */);
                    if ui
                        .add(
                            egui::TextEdit::singleline(&mut door_str)
                                .desired_width(120.0)
                                .hint_text(t("inspector.audio_room.e_g_crystalgate") /* e.g. CrystalGate */),
                        )
                        .changed()
                    {
                        room.portal_linked_door_name = if door_str.trim().is_empty() {
                            None
                        } else {
                            Some(door_str)
                        };
                        continuous_changed = true;
                    }
                });
            }
        });

        if !is_playing && (continuous_changed || discrete_changed) {
            room.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("audio_room", &(room))),
                coalesce_key: if discrete_changed {
                    None
                } else {
                    Some(format!("audio_room:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 35. Audio Bank & Bus Layout ───────────────────────────

struct AudioBankInspector;

impl ComponentInspector for AudioBankInspector {
    fn type_id(&self) -> &'static str {
        "audio_bank"
    }
    fn title(&self) -> &'static str {
        "Audio Bank & Mixer Layout"
    }
    fn icon(&self) -> &'static str {
        "🎚"
    }
    fn interactive_in_play(&self) -> bool {
        true
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("audio_bank")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("audio_bank", &(AudioBankComp::default()))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("audio_bank")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut bank) = bp.get_comp::<AudioBankComp>("audio_bank") else {
            return ComponentEditOut::default();
        };
        let is_playing = ui_state.viewport_ctx.is_playing;
        if let Some(ref rt) = ui_state.viewport_ctx.audio_bank_rt {
            let banks_str = if rt.loaded_banks.is_empty() {
                "-".to_string()
            } else {
                rt.loaded_banks.join(", ")
            };
            ui.small(tf("inspector.audio_bank.loaded_banks_banks_str_manifest", &[("banks_str", &banks_str), ("manifest_event_count", &rt.manifest_event_count)]) /* Loaded Banks: {banks_str} | Manifest Events: {manifest_event_count} */);
        }

        let mut continuous_changed = false;
        let mut discrete_changed = false;
        ui.add_enabled_ui(!is_playing, |ui| {
            let backend_lbl = |b: AudioBackendKind| -> &'static str {
                match b {
                    AudioBackendKind::Auto => t("inspector.audio_bank.auto") /* Auto */,
                    AudioBackendKind::Native => t("inspector.audio_bank.native") /* Native */,
                    AudioBackendKind::Wwise => "Wwise",
                    AudioBackendKind::Null => t("inspector.audio_bank.null") /* Null */,
                }
            };
            ui.horizontal(|ui| {
                discrete_changed |= ui.checkbox(&mut bank.enabled, t("common.enabled") /* Enabled */).changed();
                ui.label(t("inspector.audio_bank.backend") /* Backend: */);
                egui::ComboBox::from_id_salt(("audio_bank_backend", id.0))
                    .selected_text(backend_lbl(bank.backend_preference))
                    .show_ui(ui, |ui| {
                        for b in [
                            AudioBackendKind::Auto,
                            AudioBackendKind::Native,
                            AudioBackendKind::Wwise,
                            AudioBackendKind::Null,
                        ] {
                            discrete_changed |= ui
                                .selectable_value(&mut bank.backend_preference, b, backend_lbl(b))
                                .changed();
                        }
                    });
            });

            ui.horizontal(|ui| {
                ui.label(t("inspector.audio_bank.soundbanks") /* SoundBanks: */);
                if ui
                    .add(egui::TextEdit::singleline(&mut bank.soundbanks_root).desired_width(145.0))
                    .changed()
                {
                    continuous_changed = true;
                }
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.audio_bank.manifest") /* Manifest: */);
                let mut mstr = bank.manifest_path.clone().unwrap_or_default();
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut mstr)
                            .desired_width(120.0)
                            .hint_text("SoundBanksInfo.json"),
                    )
                    .changed()
                {
                    bank.manifest_path = if mstr.trim().is_empty() {
                        None
                    } else {
                        Some(mstr)
                    };
                    continuous_changed = true;
                }
                if ui.small_button("📂...").clicked() {
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter(t("inspector.audio_bank.wwise_manifest") /* Wwise Manifest */, &["json", "h", "hpp"])
                        .pick_file()
                    {
                        bank.manifest_path = Some(p.display().to_string());
                        discrete_changed = true;
                    }
                }
            });

            ui.horizontal(|ui| {
                discrete_changed |= ui
                    .checkbox(&mut bank.profiler_enabled, t("inspector.audio_bank.wwise_profiler") /* Wwise Profiler */)
                    .changed();
                ui.label(t("inspector.audio_bank.port") /* Port: */);
                continuous_changed |= ui.add(egui::DragValue::new(&mut bank.profiler_port)).changed();
            });

            // Preload SoundBanks list
            ui.horizontal_wrapped(|ui| {
                ui.small(tf("inspector.audio_bank.init_init_bank_preload", &[("init_bank", &bank.init_bank)]) /* Init: {init_bank} | Preload: */);
                let mut rm_idx: Option<usize> = None;
                for (i, b) in bank.preload_banks.iter().enumerate() {
                    ui.small(b);
                    if ui.small_button("×").clicked() {
                        rm_idx = Some(i);
                    }
                }
                if let Some(i) = rm_idx {
                    bank.preload_banks.remove(i);
                    discrete_changed = true;
                }
            });
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut ui_state.audio_new_bank_name)
                        .desired_width(110.0)
                        .hint_text("Main.bnk"),
                );
                if ui.small_button(t("inspector.audio_bank.bank") /* + Bank */).clicked()
                    && !ui_state.audio_new_bank_name.trim().is_empty()
                {
                    let name = ui_state.audio_new_bank_name.trim().to_string();
                    if !bank
                        .preload_banks
                        .iter()
                        .any(|x| x.eq_ignore_ascii_case(&name))
                    {
                        bank.preload_banks.push(name);
                        discrete_changed = true;
                    }
                    ui_state.audio_new_bank_name.clear();
                }
            });

            // Godot Bus Layout & quick DSP effect add/toggle
            egui::CollapsingHeader::new(tf("inspector.audio_bank.godot_bus_layout_buses_count", &[("buses_count", &bank.bus_layout.buses.len()), ("event_map_count", &bank.event_map.len())]) /* Godot Bus Layout ({buses_count} buses, {event_map_count} mapped events) */)
            .id_salt(("audio_bank_buses", id.0))
            .default_open(false)
            .show(ui, |ui| {
                for b in &mut bank.bus_layout.buses {
                    ui.horizontal(|ui| {
                        ui.strong(&b.name);
                        continuous_changed |= ui
                            .add(egui::DragValue::new(&mut b.volume_db).speed(0.2).range(-60.0..=12.0).suffix(" dB"))
                            .changed();
                        discrete_changed |= ui.checkbox(&mut b.mute, "M").on_hover_text(t("inspector.audio_bank.mute") /* Mute */).changed();
                        discrete_changed |= ui.checkbox(&mut b.solo, "S").on_hover_text(t("inspector.audio_bank.solo") /* Solo */).changed();
                        if ui.small_button("+ LPF").clicked() && b.effects.len() < 8 {
                            b.effects.push(AudioEffectDef::Filter {
                                mode: FilterMode::LowPass,
                                cutoff_hz: 2_400.0,
                                resonance: 0.707,
                                enabled: true,
                            });
                            discrete_changed = true;
                        }
                        if ui.small_button(t("inspector.audio_bank.rev") /* + Rev */).clicked() && b.effects.len() < 8 {
                            b.effects.push(AudioEffectDef::Reverb {
                                room_size: 0.68,
                                damping: 0.45,
                                spread: 0.85,
                                wet: 0.25,
                                dry: 0.85,
                                enabled: true,
                            });
                            discrete_changed = true;
                        }
                    });
                    if !b.effects.is_empty() {
                        let mut rm_fx: Option<usize> = None;
                        for (idx, fx) in b.effects.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.add_space(12.0);
                                ui.small(format!("- {}", fx.label()));
                                if ui.small_button("×").clicked() {
                                    rm_fx = Some(idx);
                                }
                            });
                        }
                        if let Some(i) = rm_fx {
                            b.effects.remove(i);
                            discrete_changed = true;
                        }
                    }
                }
            });
        });

        if !is_playing && (continuous_changed || discrete_changed) {
            bank.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("audio_bank", &(bank))),
                coalesce_key: if discrete_changed {
                    None
                } else {
                    Some(format!("audio_bank:{}", id.0))
                },
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 36. CustomDataComp ───────────────────────────

struct CustomDataInspector;

impl ComponentInspector for CustomDataInspector {
    fn type_id(&self) -> &'static str {
        "custom_data"
    }
    fn title(&self) -> &'static str {
        "Custom Data"
    }
    fn icon(&self) -> &'static str {
        "🗂"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("custom_data")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("custom_data", &CustomDataComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("custom_data")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut data) = bp.get_comp::<CustomDataComp>("custom_data") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let mut remove_key: Option<String> = None;

        for (k, v) in data.values.iter_mut() {
            ui.horizontal(|ui| {
                ui.monospace(k.as_str());
                let draft_id = ui.make_persistent_id(("custom_data_val", id.0, k.as_str()));
                let mut raw = ui
                    .ctx()
                    .data(|d| d.get_temp::<String>(draft_id))
                    .unwrap_or_else(|| serde_json::to_string(v).unwrap_or_default());
                let resp = ui.add(egui::TextEdit::singleline(&mut raw).desired_width(130.0));
                if resp.has_focus() || resp.changed() {
                    ui.ctx().data_mut(|d| d.insert_temp(draft_id, raw.clone()));
                }
                let enter_pressed = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if resp.lost_focus() || enter_pressed {
                    ui.ctx().data_mut(|d| d.remove_temp::<String>(draft_id));
                    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&raw) {
                        if *v != parsed {
                            *v = parsed;
                            changed = true;
                        }
                    } else if *v != serde_json::Value::String(raw.clone()) {
                        *v = serde_json::Value::String(raw);
                        changed = true;
                    }
                }
                if ui.small_button("✕").clicked() {
                    ui.ctx().data_mut(|d| d.remove_temp::<String>(draft_id));
                    remove_key = Some(k.clone());
                }
            });
        }
        if let Some(k) = remove_key {
            data.values.remove(&k);
            changed = true;
        }
        let new_key_id = ui.make_persistent_id(("custom_data_new_key", id.0));
        let mut new_key = ui
            .ctx()
            .data(|d| d.get_temp::<String>(new_key_id))
            .unwrap_or_default();
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut new_key)
                    .desired_width(110.0)
                    .hint_text(t("inspector.custom_data.new_key") /* new_key */),
            );
            if ui.small_button(t("inspector.custom_data.add_entry") /* + Add Entry */).clicked() {
                let key = if new_key.trim().is_empty() {
                    format!("key_{}", data.values.len() + 1)
                } else {
                    new_key.trim().to_string()
                };
                data.values.insert(key, serde_json::json!(0));
                new_key.clear();
                changed = true;
            }
        });
        ui.ctx().data_mut(|d| d.insert_temp(new_key_id, new_key));

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("custom_data", &data)),
                coalesce_key: Some(format!("custom_data:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 37. PrefabRefComp ───────────────────────────

struct PrefabRefInspector;

impl ComponentInspector for PrefabRefInspector {
    fn type_id(&self) -> &'static str {
        "prefab_ref"
    }
    fn title(&self) -> &'static str {
        "Prefab Ref"
    }
    fn icon(&self) -> &'static str {
        "📦"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("prefab_ref")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set(
            "prefab_ref",
            &PrefabRefComp {
                source_uri: "res://prefabs/item.prefab.ron".into(),
                ..Default::default()
            },
        )
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("prefab_ref")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut pref) = bp.get_comp::<PrefabRefComp>("prefab_ref") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label(t("inspector.prefab_ref.source_uri") /* Source URI */);
            if ui.text_edit_singleline(&mut pref.source_uri).changed() {
                changed = true;
            }
        });
        ui.small(tf("inspector.prefab_ref.overrides_overrides_count_field_s", &[("overrides_count", &pref.overrides.len())]) /* Overrides: {overrides_count} field(s) */);
        if !pref.overrides.is_empty() && ui.small_button(t("inspector.prefab_ref.clear_overrides") /* Clear Overrides */).clicked() {
            pref.overrides.clear();
            changed = true;
        }
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("prefab_ref", &pref)),
                coalesce_key: Some(format!("prefab_ref:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 38. ColliderLayerComp ───────────────────────────

struct ColliderLayerInspector;

impl ComponentInspector for ColliderLayerInspector {
    fn type_id(&self) -> &'static str {
        "collider_layer"
    }
    fn title(&self) -> &'static str {
        "Collider Layer"
    }
    fn icon(&self) -> &'static str {
        "🛡"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("collider_layer")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("collider_layer", &ColliderLayerComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("collider_layer")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut col) = bp.get_comp::<ColliderLayerComp>("collider_layer") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label(t("inspector.collider_layer.layer_bits") /* Layer Bits */);
            changed |= ui.add(egui::DragValue::new(&mut col.layer_bits)).changed();
            ui.label(t("inspector.collider_layer.mask_bits") /* Mask Bits */);
            changed |= ui.add(egui::DragValue::new(&mut col.mask_bits)).changed();
        });
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut col.solid, t("inspector.collider_layer.solid") /* Solid */).changed();
            changed |= ui.checkbox(&mut col.trigger_only, t("inspector.collider_layer.trigger_only") /* Trigger Only */).changed();
            changed |= ui.checkbox(&mut col.affects_nav, t("inspector.collider_layer.affects_nav") /* Affects Nav */).changed();
        });
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("collider_layer", &col)),
                coalesce_key: Some(format!("collider_layer:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 39. UiCanvasComp ───────────────────────────

struct UiCanvasInspector;

impl ComponentInspector for UiCanvasInspector {
    fn type_id(&self) -> &'static str {
        "ui_canvas"
    }
    fn title(&self) -> &'static str {
        "UI Canvas"
    }
    fn icon(&self) -> &'static str {
        "🖼"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("ui_canvas")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        let mut canvas = UiCanvasComp::default();
        canvas.root.children.push(UiNode::label(
            "title_label",
            "SPLAX HUD",
            UiAnchor::TopLeft,
            [12.0, 12.0],
        ));
        EntityPatch::default().with_set("ui_canvas", &canvas)
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("ui_canvas")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut canvas) = bp.get_comp::<UiCanvasComp>("ui_canvas") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut canvas.enabled, t("common.enabled") /* Enabled */).changed();
            ui.label(t("inspector.ui_canvas.layer_order") /* Layer Order */);
            changed |= ui.add(egui::DragValue::new(&mut canvas.layer_order)).changed();
        });
        ui.separator();
        fn draw_ui_node_tree(ui: &mut egui::Ui, nodes: &mut Vec<UiNode>, depth: usize) -> bool {
            let mut dirty = false;
            let mut remove_idx: Option<usize> = None;
            for (idx, node) in nodes.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    if depth > 0 {
                        ui.add_space((depth as f32) * 12.0);
                    }
                    dirty |= ui.checkbox(&mut node.visible, "").changed();
                    ui.monospace(&node.id);
                    dirty |= ui
                        .add(egui::TextEdit::singleline(&mut node.text).desired_width(120.0))
                        .changed();
                    if ui.small_button("✕").clicked() {
                        remove_idx = Some(idx);
                    }
                });
                if !node.children.is_empty() {
                    dirty |= draw_ui_node_tree(ui, &mut node.children, depth + 1);
                }
            }
            if let Some(i) = remove_idx {
                nodes.remove(i);
                dirty = true;
            }
            dirty
        }
        changed |= draw_ui_node_tree(ui, &mut canvas.root.children, 0);
        ui.horizontal(|ui| {
            if ui.small_button(t("inspector.ui_canvas.label") /* + Label */).clicked() {
                let nid = format!("label_{}", canvas.root.children.len() + 1);
                canvas.root.children.push(UiNode::label(
                    nid,
                    "NEW LABEL",
                    UiAnchor::TopLeft,
                    [12.0, 12.0 + 22.0 * canvas.root.children.len() as f32],
                ));
                changed = true;
            }
            if ui.small_button(t("inspector.ui_canvas.button") /* + Button */).clicked() {
                let nid = format!("btn_{}", canvas.root.children.len() + 1);
                canvas.root.children.push(UiNode::button(
                    nid,
                    "CLICK",
                    UiAnchor::BottomLeft,
                    [12.0, -40.0],
                    [110.0, 28.0],
                ));
                changed = true;
            }
            if ui.small_button(t("inspector.ui_canvas.bar") /* + Bar */).clicked() {
                let nid = format!("bar_{}", canvas.root.children.len() + 1);
                canvas.root.children.push(UiNode::progress_bar(
                    nid,
                    UiAnchor::TopLeft,
                    [12.0, 40.0],
                    [140.0, 14.0],
                    0.75,
                    [64, 220, 96, 255],
                ));
                changed = true;
            }
        });
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("ui_canvas", &canvas)),
                coalesce_key: Some(format!("ui_canvas:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 41. PlayerInput (Enhanced Input) ───────────────────────────

struct PlayerInputInspector;

impl ComponentInspector for PlayerInputInspector {
    fn type_id(&self) -> &'static str {
        "player_input"
    }
    fn title(&self) -> &'static str {
        "Player Input (Enhanced)"
    }
    fn icon(&self) -> &'static str {
        "🎮"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("player_input")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("player_input", &engine_input::PlayerInputComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("player_input")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut pi) = bp.get_comp::<engine_input::PlayerInputComp>("player_input") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label(t("inspector.player_input.player_index") /* Player Index: */);
            let mut idx = pi.player_index;
            if ui.add(egui::DragValue::new(&mut idx).range(0..=3)).changed() {
                pi.player_index = idx;
                changed = true;
            }
            changed |= ui.checkbox(&mut pi.auto_possess, t("inspector.player_input.auto_possess") /* Auto Possess */).changed();
            changed |= ui
                .checkbox(&mut pi.block_when_ui_focused, t("inspector.player_input.block_on_ui") /* Block On UI */)
                .changed();
        });
        ui.horizontal(|ui| {
            let mut custom_gp = pi.paired_gamepad_slot.is_some();
            if ui.checkbox(&mut custom_gp, t("inspector.player_input.explicit_gamepad_slot") /* Explicit Gamepad Slot */).changed() {
                pi.paired_gamepad_slot = if custom_gp { Some(pi.player_index) } else { None };
                changed = true;
            }
            if let Some(ref mut slot) = pi.paired_gamepad_slot {
                changed |= ui.add(egui::DragValue::new(slot).range(0..=3)).changed();
            }
        });
        ui.horizontal(|ui| {
            ui.label(tf("inspector.player_input.default_imcs_default_contexts_count", &[("default_contexts_count", &pi.default_contexts.len())]) /* Default IMCs ({default_contexts_count}): */);
            if ui.small_button("+ IMC").clicked() {
                pi.default_contexts.push(engine_input::ContextBindingEntry {
                    context: "IMC_Gameplay".into(),
                    priority: 0,
                });
                changed = true;
            }
        });
        let mut rm: Option<usize> = None;
        for (i, c) in pi.default_contexts.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                changed |= ui
                    .add(egui::TextEdit::singleline(&mut c.context).desired_width(120.0))
                    .changed();
                changed |= ui.add(egui::DragValue::new(&mut c.priority).prefix("P:")).changed();
                if ui.small_button("×").clicked() {
                    rm = Some(i);
                }
            });
        }
        if let Some(i) = rm {
            pi.default_contexts.remove(i);
            changed = true;
        }
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("player_input", &pi)),
                coalesce_key: Some(format!("player_input:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 42. SplineComp ───────────────────────────

struct SplineInspector;

impl ComponentInspector for SplineInspector {
    fn type_id(&self) -> &'static str {
        "spline"
    }
    fn title(&self) -> &'static str {
        "Spline (Parametric 3D)"
    }
    fn icon(&self) -> &'static str {
        "〰️"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("spline")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind: u16) -> EntityPatch {
        EntityPatch::default().with_set("spline", &engine_curve::SplineComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("spline")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut sp) = bp.get_comp::<engine_curve::SplineComp>("spline") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let mut discrete = false;
        let curve_kind_lbl = |k: engine_curve::CurveKind| -> &'static str {
            match k {
                engine_curve::CurveKind::Polyline => t("inspector.spline.polyline") /* Polyline */,
                engine_curve::CurveKind::CatmullRom => t("inspector.spline.catmullrom") /* CatmullRom */,
                engine_curve::CurveKind::CubicBezier => t("inspector.spline.cubicbezier") /* CubicBezier */,
            }
        };
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt(("spline_kind", id.0))
                .selected_text(curve_kind_lbl(sp.spline.kind))
                .width(105.0)
                .show_ui(ui, |ui| {
                    for k in [
                        engine_curve::CurveKind::Polyline,
                        engine_curve::CurveKind::CatmullRom,
                        engine_curve::CurveKind::CubicBezier,
                    ] {
                        if ui.selectable_label(sp.spline.kind == k, curve_kind_lbl(k)).clicked() {
                            sp.spline.kind = k;
                            changed = true;
                            discrete = true;
                        }
                    }
                });
            if ui.checkbox(&mut sp.spline.closed, t("inspector.spline.closed") /* Closed */).changed() {
                changed = true;
                discrete = true;
            }
            if ui.checkbox(&mut sp.show_width_ribbon, t("inspector.spline.ribbon") /* Ribbon */).changed() {
                changed = true;
                discrete = true;
            }
        });
        let lut = sp.lut_readonly();
        ui.horizontal(|ui| {
            ui.small(tf("inspector.spline.pts_points_count_len_total", &[("points_count", &sp.spline.points.len()), ("total_length", &format!("{:.2}", lut.total_length))]) /* Pts: {points_count} | Len: {total_length}m */);
            if ui.small_button(t("inspector.spline.point") /* + Point */).clicked() {
                let last = sp
                    .spline
                    .points
                    .last()
                    .map(|p| p.pos)
                    .unwrap_or([0.0; 3]);
                sp.spline
                    .points
                    .push(engine_curve::ControlPoint::at([last[0] + 1.5, last[1], last[2]]));
                changed = true;
                discrete = true;
            }
        });
        let mut rm: Option<usize> = None;
        let can_rm = sp.spline.points.len() > 2;
        for (i, pt) in sp.spline.points.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                ui.small(format!("#{i}"));
                changed |= drag_vec3(ui, &mut pt.pos, 0.05);
                changed |= ui
                    .add(egui::DragValue::new(&mut pt.radius).speed(0.02).range(0.02..=20.0).prefix("R:"))
                    .changed();
                if can_rm && ui.small_button("×").clicked() {
                    rm = Some(i);
                }
            });
        }
        if let Some(i) = rm {
            sp.spline.points.remove(i);
            changed = true;
            discrete = true;
        }
        if changed {
            sp.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("spline", &sp)),
                coalesce_key: if discrete { None } else { Some(format!("spline:{}", id.0)) },
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 43. SplineFollowerComp ───────────────────────────

struct SplineFollowerInspector;

impl ComponentInspector for SplineFollowerInspector {
    fn type_id(&self) -> &'static str {
        "spline_follower"
    }
    fn title(&self) -> &'static str {
        "Spline Follower (Rail)"
    }
    fn icon(&self) -> &'static str {
        "🚆"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("spline_follower")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind: u16) -> EntityPatch {
        EntityPatch::default()
            .with_set("spline_follower", &engine_curve::SplineFollowerComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("spline_follower")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut fol) = bp.get_comp::<engine_curve::SplineFollowerComp>("spline_follower") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut fol.enabled, t("common.enabled") /* Enabled */).changed();
            ui.label(t("inspector.spline_follower.spline_id") /* Spline ID: */);
            changed |= ui.add(egui::DragValue::new(&mut fol.spline_entity_id)).changed();
        });
        let loop_mode_lbl = |lm: engine_curve::SplineLoopMode| -> &'static str {
            match lm {
                engine_curve::SplineLoopMode::Once => t("inspector.spline_follower.once") /* Once */,
                engine_curve::SplineLoopMode::Loop => t("inspector.spline_follower.loop") /* Loop */,
                engine_curve::SplineLoopMode::PingPong => t("inspector.spline_follower.pingpong") /* PingPong */,
            }
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.spline_follower.speed") /* Speed: */);
            changed |= ui
                .add(egui::DragValue::new(&mut fol.speed).speed(0.1).range(-100.0..=100.0))
                .changed();
            egui::ComboBox::from_id_salt(("fol_loop", id.0))
                .selected_text(loop_mode_lbl(fol.loop_mode))
                .width(85.0)
                .show_ui(ui, |ui| {
                    for lm in [
                        engine_curve::SplineLoopMode::Once,
                        engine_curve::SplineLoopMode::Loop,
                        engine_curve::SplineLoopMode::PingPong,
                    ] {
                        if ui.selectable_label(fol.loop_mode == lm, loop_mode_lbl(lm)).clicked() {
                            fol.loop_mode = lm;
                            changed = true;
                        }
                    }
                });
        });
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut fol.orient_to_tangent, t("inspector.spline_follower.orient") /* Orient */).changed();
            changed |= ui.checkbox(&mut fol.apply_bank, t("inspector.spline_follower.bank") /* Bank */).changed();
        });
        if changed {
            fol.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("spline_follower", &fol)),
                coalesce_key: Some(format!("spline_fol:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 44. SplineSweepComp ───────────────────────────

struct SplineSweepInspector;

impl ComponentInspector for SplineSweepInspector {
    fn type_id(&self) -> &'static str {
        "spline_sweep"
    }
    fn title(&self) -> &'static str {
        "Spline Sweep (Direct Surfel)"
    }
    fn icon(&self) -> &'static str {
        "🪢"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("spline_sweep")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind: u16) -> EntityPatch {
        EntityPatch::default()
            .with_set("spline_sweep", &engine_curve::SplineSweepComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("spline_sweep")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut sw) = bp.get_comp::<engine_curve::SplineSweepComp>("spline_sweep") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut sw.enabled, t("common.enabled") /* Enabled */).changed();
            changed |= ui.checkbox(&mut sw.cap_ends, t("inspector.spline_sweep.cap_ends") /* Cap Ends */).changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.spline_sweep.step_segs") /* Step / Segs: */);
            changed |= ui
                .add(egui::DragValue::new(&mut sw.ring_step).speed(0.01).range(0.04..=2.0))
                .changed();
            changed |= ui
                .add(egui::DragValue::new(&mut sw.radial_segments).range(4..=40))
                .changed();
        });
        let cur_prof = match sw.profile {
            engine_curve::SweepProfile::Circle => "Circle",
            engine_curve::SweepProfile::RoundedRect { .. } => "RoundedRect",
            engine_curve::SweepProfile::Ribbon { .. } => "Ribbon",
            engine_curve::SweepProfile::Polygon2D { .. } => "Polygon2D",
        };
        let prof_disp = match cur_prof {
            "Circle" => t("inspector.spline_sweep.circle") /* Circle */,
            "RoundedRect" => t("inspector.spline_sweep.roundedrect") /* RoundedRect */,
            "Ribbon" => t("inspector.spline_sweep.ribbon") /* Ribbon */,
            _ => t("inspector.spline_sweep.polygon2d") /* Polygon2D */,
        };
        egui::ComboBox::from_id_salt(("sweep_prof", id.0))
            .selected_text(prof_disp)
            .show_ui(ui, |ui| {
                for (lbl, disp, p) in [
                    ("Circle", t("inspector.spline_sweep.circle") /* Circle */, engine_curve::SweepProfile::Circle),
                    (
                        "RoundedRect",
                        t("inspector.spline_sweep.roundedrect") /* RoundedRect */,
                        engine_curve::SweepProfile::RoundedRect {
                            aspect: 1.6,
                            corner_radius: 0.2,
                        },
                    ),
                    (
                        "Ribbon",
                        t("inspector.spline_sweep.ribbon") /* Ribbon */,
                        engine_curve::SweepProfile::Ribbon { thickness: 0.12 },
                    ),
                ] {
                    if ui.selectable_label(cur_prof == lbl, disp).clicked() && cur_prof != lbl {
                        sw.profile = p;
                        changed = true;
                    }
                }
            });
        if changed {
            sw.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("spline_sweep", &sw)),
                coalesce_key: Some(format!("spline_sweep:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 45. VfxEmitterComp ───────────────────────────

struct VfxEmitterInspector;

impl ComponentInspector for VfxEmitterInspector {
    fn type_id(&self) -> &'static str {
        "vfx_emitter"
    }
    fn title(&self) -> &'static str {
        "VFX Emitter (Recipe)"
    }
    fn icon(&self) -> &'static str {
        "✨"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("vfx_emitter")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("vfx_emitter", &engine_vfx::VfxEmitterComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("vfx_emitter")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut em) = bp.get_comp::<engine_vfx::VfxEmitterComp>("vfx_emitter") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let mut discrete = false;
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut em.enabled, t("common.enabled") /* Enabled */).changed();
            changed |= ui.checkbox(&mut em.auto_play, t("common.auto_play") /* Auto Play */).changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.vfx_emitter.recipe") /* Recipe: */);
            changed |= ui
                .add(egui::TextEdit::singleline(&mut em.recipe_uri).desired_width(150.0))
                .changed();
        });
        ui.horizontal_wrapped(|ui| {
            for preset in engine_vfx::VfxRecipeAsset::builtin_presets() {
                if ui.small_button(&preset.name).clicked() && em.recipe_uri != preset.name {
                    em.recipe_uri = preset.name;
                    em.inline_recipe = None;
                    changed = true;
                    discrete = true;
                }
            }
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.vfx_emitter.scale") /* Scale: */);
            changed |= ui
                .add(egui::DragValue::new(&mut em.scale).speed(0.05).range(0.05..=20.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.vfx_emitter.offset") /* Offset: */);
            changed |= drag_vec3(ui, &mut em.local_offset, 0.02);
        });
        if changed {
            em.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("vfx_emitter", &em)),
                coalesce_key: if discrete { None } else { Some(format!("vfx_em:{}", id.0)) },
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 46. RibbonTrailComp ───────────────────────────

struct RibbonTrailInspector;

impl ComponentInspector for RibbonTrailInspector {
    fn type_id(&self) -> &'static str {
        "ribbon_trail"
    }
    fn title(&self) -> &'static str {
        "Ribbon Trail (Slash/Glow)"
    }
    fn icon(&self) -> &'static str {
        "⚔"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("ribbon_trail")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("ribbon_trail", &engine_vfx::RibbonTrailComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("ribbon_trail")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut rib) = bp.get_comp::<engine_vfx::RibbonTrailComp>("ribbon_trail") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let mut discrete = false;
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut rib.enabled, t("common.enabled") /* Enabled */).changed();
            changed |= ui.checkbox(&mut rib.emitting, t("inspector.ribbon_trail.emitting") /* Emitting */).changed();
        });
        let rib_mode_lbl = |m: engine_vfx::RibbonRenderMode| -> &'static str {
            match m {
                engine_vfx::RibbonRenderMode::OpaquePixelSlash => t("inspector.ribbon_trail.opaquepixelslash") /* OpaquePixelSlash */,
                engine_vfx::RibbonRenderMode::VolumetricGlow => t("inspector.ribbon_trail.volumetricglow") /* VolumetricGlow */,
            }
        };
        egui::ComboBox::from_id_salt(("rib_mode", id.0))
            .selected_text(rib_mode_lbl(rib.render_mode))
            .show_ui(ui, |ui| {
                for m in [
                    engine_vfx::RibbonRenderMode::OpaquePixelSlash,
                    engine_vfx::RibbonRenderMode::VolumetricGlow,
                ] {
                    if ui.selectable_label(rib.render_mode == m, rib_mode_lbl(m)).clicked() {
                        rib.render_mode = m;
                        changed = true;
                        discrete = true;
                    }
                }
            });
        ui.horizontal(|ui| {
            ui.label(t("inspector.ribbon_trail.life_s") /* Life(s): */);
            changed |= ui
                .add(egui::DragValue::new(&mut rib.lifetime_sec).speed(0.02).range(0.02..=5.0))
                .changed();
            ui.label(t("inspector.ribbon_trail.thick") /* Thick: */);
            changed |= ui
                .add(egui::DragValue::new(&mut rib.thickness).speed(0.005).range(0.005..=1.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.ribbon_trail.base") /* Base: */);
            changed |= drag_vec3(ui, &mut rib.base_offset_local, 0.02);
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.ribbon_trail.tip") /* Tip: */);
            changed |= drag_vec3(ui, &mut rib.tip_offset_local, 0.02);
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.ribbon_trail.emissive") /* Emissive: */);
            changed |= ui
                .add(egui::DragValue::new(&mut rib.emissive_intensity).speed(0.1).range(0.0..=30.0))
                .changed();
            ui.label(t("inspector.ribbon_trail.subdiv") /* Subdiv: */);
            changed |= ui
                .add(egui::DragValue::new(&mut rib.subdivisions_per_seg).range(1..=12))
                .changed();
        });
        egui::CollapsingHeader::new(t("inspector.ribbon_trail.width_over_life") /* Width Over Life */)
            .id_salt(("rib_wcurve", id.0))
            .default_open(false)
            .show(ui, |ui| {
                changed |= crate::curve_ui::draw_curve1d_editor(
                    ui,
                    ("rib_width_curve", id.0),
                    &mut rib.width_over_life,
                    72.0,
                );
            });
        egui::CollapsingHeader::new(t("inspector.ribbon_trail.color_over_life") /* Color Over Life */)
            .id_salt(("rib_cgrad", id.0))
            .default_open(false)
            .show(ui, |ui| {
                changed |= crate::curve_ui::draw_color_gradient_editor(
                    ui,
                    &mut rib.color_over_life,
                );
            });
        if changed {
            rib.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("ribbon_trail", &rib)),
                coalesce_key: if discrete { None } else { Some(format!("rib:{}", id.0)) },
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 47. SurfaceMaterialComp ───────────────────────────

struct SurfaceMaterialInspector;

impl ComponentInspector for SurfaceMaterialInspector {
    fn type_id(&self) -> &'static str {
        "surface_material"
    }
    fn title(&self) -> &'static str {
        "Surface Material (Contact)"
    }
    fn icon(&self) -> &'static str {
        "🧱"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("surface_material")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default()
            .with_set("surface_material", &engine_vfx::SurfaceMaterialComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("surface_material")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut sm) = bp.get_comp::<engine_vfx::SurfaceMaterialComp>("surface_material") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label(t("inspector.surface_material.material") /* Material: */);
            changed |= ui
                .add(egui::TextEdit::singleline(&mut sm.material).desired_width(140.0))
                .changed();
        });
        ui.horizontal_wrapped(|ui| {
            for (tag, disp) in [
                ("stone", t("inspector.surface_material.stone") /* stone */),
                ("metal", t("inspector.surface_material.metal") /* metal */),
                ("wood", t("inspector.surface_material.wood") /* wood */),
                ("grass", t("inspector.surface_material.grass") /* grass */),
                ("dirt", t("inspector.surface_material.dirt") /* dirt */),
                ("water", t("inspector.surface_material.water") /* water */),
                ("flesh", t("inspector.surface_material.flesh") /* flesh */),
                ("ice", t("inspector.surface_material.ice") /* ice */),
            ] {
                if ui.small_button(disp).clicked() && sm.material != tag {
                    sm.material = tag.to_string();
                    changed = true;
                }
            }
        });
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("surface_material", &sm)),
                coalesce_key: Some(format!("surf_mat:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 48. VirtualCameraComp ───────────────────────────

struct VirtualCameraInspector;

impl ComponentInspector for VirtualCameraInspector {
    fn type_id(&self) -> &'static str {
        "virtual_camera"
    }
    fn title(&self) -> &'static str {
        "Virtual Camera (Cinemachine)"
    }
    fn icon(&self) -> &'static str {
        "🎥"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("virtual_camera")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default()
            .with_set("virtual_camera", &engine_cinematics::VirtualCameraComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("virtual_camera")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut vc) = bp.get_comp::<engine_cinematics::VirtualCameraComp>("virtual_camera")
        else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut vc.enabled, t("common.enabled") /* Enabled */).changed();
            ui.label(t("inspector.virtual_camera.priority") /* Priority: */);
            changed |= ui.add(egui::DragValue::new(&mut vc.priority)).changed();
            ui.label(t("inspector.virtual_camera.p") /* P#: */);
            changed |= ui.add(egui::DragValue::new(&mut vc.player_index).range(0..=3)).changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.virtual_camera.fov") /* FOV: */);
            changed |= ui
                .add(egui::DragValue::new(&mut vc.lens.fov_y_deg).speed(0.5).range(10.0..=140.0))
                .changed();
            ui.label(t("inspector.virtual_camera.roll") /* Roll°: */);
            changed |= ui
                .add(egui::DragValue::new(&mut vc.lens.roll_deg).speed(0.5).range(-180.0..=180.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.virtual_camera.blend_s") /* Blend(s): */);
            changed |= ui
                .add(egui::DragValue::new(&mut vc.blend_in.duration).speed(0.05).range(0.0..=10.0))
                .changed();
            let mut has_sa = vc.spring_arm.is_some();
            if ui.checkbox(&mut has_sa, t("inspector.virtual_camera.springarm") /* SpringArm */).changed() {
                vc.spring_arm = if has_sa {
                    Some(engine_cinematics::SpringArmConfig::default())
                } else {
                    None
                };
                changed = true;
            }
        });
        // Camera Body Mode selector (Fixed / FollowTarget / DollyOnSpline / ThirdPersonOrbit)
        let body_label = match vc.body {
            engine_cinematics::CameraBodyMode::Fixed => {
                t("inspector.virtual_camera.body_fixed") /* Fixed */
            }
            engine_cinematics::CameraBodyMode::FollowTarget { .. } => {
                t("inspector.virtual_camera.body_follow") /* Follow Target */
            }
            engine_cinematics::CameraBodyMode::DollyOnSpline { .. } => {
                t("inspector.virtual_camera.body_dolly") /* Dolly On Spline */
            }
            engine_cinematics::CameraBodyMode::ThirdPersonOrbit { .. } => {
                t("inspector.virtual_camera.body_third_person") /* Third-Person Orbit */
            }
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.virtual_camera.body_mode") /* Body Mode: */);
            let mut mode_idx: u8 = match vc.body {
                engine_cinematics::CameraBodyMode::Fixed => 0,
                engine_cinematics::CameraBodyMode::FollowTarget { .. } => 1,
                engine_cinematics::CameraBodyMode::DollyOnSpline { .. } => 2,
                engine_cinematics::CameraBodyMode::ThirdPersonOrbit { .. } => 3,
            };
            let prev_idx = mode_idx;
            egui::ComboBox::from_id_salt(("vcam_body_mode", id.0))
                .selected_text(body_label)
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut mode_idx,
                        0,
                        t("inspector.virtual_camera.body_fixed") /* Fixed */,
                    );
                    ui.selectable_value(
                        &mut mode_idx,
                        1,
                        t("inspector.virtual_camera.body_follow") /* Follow Target */,
                    );
                    ui.selectable_value(
                        &mut mode_idx,
                        2,
                        t("inspector.virtual_camera.body_dolly") /* Dolly On Spline */,
                    );
                    ui.selectable_value(
                        &mut mode_idx,
                        3,
                        t("inspector.virtual_camera.body_third_person") /* Third-Person Orbit */,
                    );
                });
            if mode_idx != prev_idx {
                let prev_target = match vc.body {
                    engine_cinematics::CameraBodyMode::FollowTarget { target_entity, .. }
                    | engine_cinematics::CameraBodyMode::ThirdPersonOrbit { target_entity, .. } => {
                        target_entity
                    }
                    _ => 1,
                };
                vc.body = match mode_idx {
                    0 => engine_cinematics::CameraBodyMode::Fixed,
                    1 => engine_cinematics::CameraBodyMode::FollowTarget {
                        target_entity: prev_target,
                        offset: [0.0, 2.2, -5.0],
                        world_space_offset: true,
                        damping: [6.0, 6.0, 6.0],
                    },
                    2 => engine_cinematics::CameraBodyMode::DollyOnSpline {
                        spline_entity: prev_target,
                        path_t: 0.0,
                        auto_dolly_target: None,
                        damping: 6.0,
                        apply_spline_bank: false,
                    },
                    _ => engine_cinematics::CameraBodyMode::third_person_short_hike(prev_target),
                };
                changed = true;
            }
        });
        let mut apply_short_hike_preset: Option<u64> = None;
        if let engine_cinematics::CameraBodyMode::ThirdPersonOrbit {
            ref mut target_entity,
            ref mut pivot_offset,
            ref mut yaw_deg,
            ref mut pitch_deg,
            ref mut distance,
            ref mut follow_damping,
            ref mut shoulder_offset,
            ref mut mouse_sensitivity,
            ref mut zoom_speed,
            ref mut orbit_requires_rmb,
            ref mut damping_xyz,
            ref mut dead_zone_size,
            ref mut soft_zone_size,
            ref mut lookahead_time,
            ref mut lookahead_smoothing,
            ref mut lookahead_ignore_y,
            ref mut rig_top_scale,
            ref mut rig_bottom_scale,
            ref mut speed_zoom_out,
            ref mut speed_fov_boost,
            ref mut elevation_pull_back,
            ref mut auto_align_strength,
            ..
        } = vc.body
        {
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.target_id") /* Target Entity ID: */);
                changed |= ui.add(egui::DragValue::new(target_entity)).changed();
                ui.label(t("inspector.virtual_camera.distance") /* Distance: */);
                changed |= ui
                    .add(egui::DragValue::new(distance).speed(0.08).range(0.5..=60.0))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.yaw_pitch") /* Yaw / Pitch°: */);
                changed |= ui.add(egui::DragValue::new(yaw_deg).speed(0.5)).changed();
                changed |= ui
                    .add(egui::DragValue::new(pitch_deg).speed(0.5).range(-80.0..=80.0))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.pivot_offset") /* Pivot Offset: */);
                for v in pivot_offset.iter_mut() {
                    changed |= ui.add(egui::DragValue::new(v).speed(0.03)).changed();
                }
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.shoulder_offset") /* Shoulder Offset: */);
                changed |= ui
                    .add(egui::DragValue::new(shoulder_offset).speed(0.02))
                    .changed();
                ui.label(t("inspector.virtual_camera.damping") /* Damping: */);
                changed |= ui
                    .add(egui::DragValue::new(follow_damping).speed(0.2).range(0.0..=40.0))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.damping_xyz") /* Damping X/Y/Z: */);
                for v in damping_xyz.iter_mut() {
                    changed |= ui
                        .add(egui::DragValue::new(v).speed(0.15).range(0.0..=40.0))
                        .changed();
                }
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.dead_zone") /* Dead Zone X/Y/Z: */);
                for v in dead_zone_size.iter_mut() {
                    changed |= ui
                        .add(egui::DragValue::new(v).speed(0.02).range(0.0..=6.0))
                        .changed();
                }
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.soft_zone") /* Soft Zone X/Y/Z: */);
                for v in soft_zone_size.iter_mut() {
                    changed |= ui
                        .add(egui::DragValue::new(v).speed(0.04).range(0.05..=12.0))
                        .changed();
                }
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.lookahead") /* Lookahead s / Smooth: */);
                changed |= ui
                    .add(egui::DragValue::new(lookahead_time).speed(0.02).range(0.0..=2.5))
                    .changed();
                changed |= ui
                    .add(egui::DragValue::new(lookahead_smoothing).speed(0.15).range(0.5..=30.0))
                    .changed();
            });
            changed |= ui
                .checkbox(
                    lookahead_ignore_y,
                    t("inspector.virtual_camera.lookahead_ignore_y") /* Lookahead Ignore Y */,
                )
                .changed();
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.rig_scales") /* Rig Curve (Bot/Top): */);
                changed |= ui
                    .add(egui::DragValue::new(rig_bottom_scale).speed(0.02).range(0.45..=2.0))
                    .changed();
                changed |= ui
                    .add(egui::DragValue::new(rig_top_scale).speed(0.02).range(0.5..=2.5))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.speed_zoom_fov") /* Speed Zoom / FOV+: */);
                changed |= ui
                    .add(egui::DragValue::new(speed_zoom_out).speed(0.05).range(0.0..=10.0))
                    .changed();
                changed |= ui
                    .add(egui::DragValue::new(speed_fov_boost).speed(0.2).range(0.0..=25.0))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.elev_align") /* Elev Pull / AutoAlign: */);
                changed |= ui
                    .add(egui::DragValue::new(elevation_pull_back).speed(0.03).range(0.0..=3.0))
                    .changed();
                changed |= ui
                    .add(egui::DragValue::new(auto_align_strength).speed(0.05).range(0.0..=5.0))
                    .changed();
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.sensitivity") /* Mouse Sens: */);
                changed |= ui
                    .add(egui::DragValue::new(mouse_sensitivity).speed(0.01).range(0.0..=3.0))
                    .changed();
                ui.label(t("inspector.virtual_camera.zoom_speed") /* Zoom Speed: */);
                changed |= ui
                    .add(egui::DragValue::new(zoom_speed).speed(0.02).range(0.0..=4.0))
                    .changed();
            });
            ui.horizontal(|ui| {
                changed |= ui
                    .checkbox(
                        orbit_requires_rmb,
                        t("inspector.virtual_camera.rmb_orbit") /* Orbit Requires RMB */,
                    )
                    .changed();
                if ui
                    .small_button(t("inspector.virtual_camera.preset_short_hike") /* Apply A Short Hike Preset */)
                    .clicked()
                {
                    apply_short_hike_preset = Some(*target_entity);
                }
            });
        }
        if let Some(tid) = apply_short_hike_preset {
            vc.body = engine_cinematics::CameraBodyMode::third_person_short_hike(tid);
            vc.lens.fov_y_deg = 43.0;
            changed = true;
        }
        if let Some(ref mut sa) = vc.spring_arm {
            ui.horizontal(|ui| {
                ui.label(t("inspector.virtual_camera.probe_r") /* Probe R: */);
                changed |= ui
                    .add(egui::DragValue::new(&mut sa.probe_radius).speed(0.02).range(0.05..=2.0))
                    .changed();
                ui.label(t("inspector.virtual_camera.min") /* Min: */);
                changed |= ui
                    .add(egui::DragValue::new(&mut sa.min_dist).speed(0.05).range(0.15..=20.0))
                    .changed();
            });
        }
        if changed {
            vc.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("virtual_camera", &vc)),
                coalesce_key: Some(format!("vcam:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 46. CameraBrainComp ───────────────────────────

struct CameraBrainInspector;

impl ComponentInspector for CameraBrainInspector {
    fn type_id(&self) -> &'static str {
        "camera_brain"
    }
    fn title(&self) -> &'static str {
        "Camera Brain"
    }
    fn icon(&self) -> &'static str {
        "🧠"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("camera_brain")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default()
            .with_set("camera_brain", &engine_cinematics::CameraBrainComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("camera_brain")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut cb) = bp.get_comp::<engine_cinematics::CameraBrainComp>("camera_brain") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut cb.enabled, t("common.enabled") /* Enabled */).changed();
        ui.horizontal(|ui| {
            ui.label(t("inspector.camera_brain.default_blend_s") /* Default Blend(s): */);
            changed |= ui
                .add(egui::DragValue::new(&mut cb.default_blend.duration).speed(0.05).range(0.0..=10.0))
                .changed();
            ui.label(t("inspector.camera_brain.trauma_decay") /* Trauma Decay: */);
            changed |= ui
                .add(egui::DragValue::new(&mut cb.trauma_decay).speed(0.05).range(0.1..=10.0))
                .changed();
        });
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("camera_brain", &cb)),
                coalesce_key: Some(format!("cbrain:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 47. SequencerComp ───────────────────────────

struct SequencerInspector;

impl ComponentInspector for SequencerInspector {
    fn type_id(&self) -> &'static str {
        "sequencer"
    }
    fn title(&self) -> &'static str {
        "Level Sequencer"
    }
    fn icon(&self) -> &'static str {
        "🎬"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("sequencer")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("sequencer", &engine_cinematics::SequencerComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("sequencer")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut seq) = bp.get_comp::<engine_cinematics::SequencerComp>("sequencer") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.label("URI:");
            changed |= ui
                .add(egui::TextEdit::singleline(&mut seq.sequence_uri).desired_width(160.0))
                .changed();
        });
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut seq.auto_play, t("common.auto_play") /* Auto Play */).changed();
            ui.label(t("inspector.sequencer.rate") /* Rate: */);
            changed |= ui
                .add(egui::DragValue::new(&mut seq.play_rate).speed(0.05).range(-4.0..=4.0))
                .changed();
        });
        if let Some(ref asset) = seq.inline_asset {
            ui.small(tf("inspector.sequencer.inline_name_duration_s_fps", &[("name", &asset.name), ("duration", &format!("{:.2}", asset.duration)), ("fps", &format!("{:.0}", asset.fps)), ("tracks_count", &asset.tracks.len())]) /* Inline: '{name}' ({duration}s, {fps}fps, {tracks_count} tracks) */);
        }
        if ui.small_button(t("inspector.sequencer.load_bossintro_preset") /* Load BossIntro Preset */).clicked() {
            seq.inline_asset = Some(engine_cinematics::SequenceAsset::preset_boss_intro());
            changed = true;
        }
        if changed {
            seq.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("sequencer", &seq)),
                coalesce_key: Some(format!("seq:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 51. WindFieldComp ───────────────────────────

struct WindFieldInspector;

impl ComponentInspector for WindFieldInspector {
    fn type_id(&self) -> &'static str {
        "wind_field"
    }
    fn title(&self) -> &'static str {
        "Unified 3D Wind Field"
    }
    fn icon(&self) -> &'static str {
        "🌬"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("wind_field")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("wind_field", &engine_wind::WindFieldComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("wind_field")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut wf) = bp.get_comp::<engine_wind::WindFieldComp>("wind_field") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut wf.enabled, t("common.enabled") /* Enabled */).changed();
            changed |= ui.checkbox(&mut wf.follow_focus, t("inspector.wind_field.follow_focus") /* Follow Focus */).changed();
        });

        ui.horizontal_wrapped(|ui| {
            ui.label(t("common.preset") /* Preset: */);
            if ui.small_button(t("inspector.wind_field.breeze") /* Breeze */).clicked() {
                wf = engine_wind::WindFieldComp::calm_breeze();
                changed = true;
            }
            if ui.small_button(t("inspector.wind_field.gale") /* Gale */).clicked() {
                wf = engine_wind::WindFieldComp::storm_gale();
                changed = true;
            }
            if ui.small_button(t("inspector.wind_field.vortex") /* Vortex */).clicked() {
                wf = engine_wind::WindFieldComp::tornado_vortex();
                changed = true;
            }
            if ui.small_button(t("inspector.wind_field.guiding") /* Guiding */).clicked() {
                wf = engine_wind::WindFieldComp::guiding_wind([0.0, 1.0, 12.0]);
                changed = true;
            }
        });

        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_field.solver") /* Solver: */);
            let solver_lbl = |m: engine_wind::WindSolverMode| -> &'static str {
                match m {
                    engine_wind::WindSolverMode::Hybrid3dFluid => {
                        t("inspector.wind_field.hybrid_3d_fluid_gow") /* Hybrid 3D Fluid (GoW) */
                    }
                    engine_wind::WindSolverMode::AnalyticalFast => {
                        t("inspector.wind_field.analytical_fast") /* Analytical Fast */
                    }
                }
            };
            egui::ComboBox::from_id_salt(format!("wind_solver_{}", id.0))
                .selected_text(solver_lbl(wf.solver_mode))
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_value(
                            &mut wf.solver_mode,
                            engine_wind::WindSolverMode::Hybrid3dFluid,
                            solver_lbl(engine_wind::WindSolverMode::Hybrid3dFluid),
                        )
                        .changed()
                    {
                        changed = true;
                    }
                    if ui
                        .selectable_value(
                            &mut wf.solver_mode,
                            engine_wind::WindSolverMode::AnalyticalFast,
                            solver_lbl(engine_wind::WindSolverMode::AnalyticalFast),
                        )
                        .changed()
                    {
                        changed = true;
                    }
                });
        });

        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_field.dir") /* Dir: */);
            for c in 0..3 {
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut wf.global_direction[c])
                            .speed(0.05)
                            .range(-1.0..=1.0),
                    )
                    .changed();
            }
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_field.speed") /* Speed: */);
            changed |= ui
                .add(egui::DragValue::new(&mut wf.global_speed).speed(0.2).range(0.0..=40.0))
                .changed();
            ui.label(t("inspector.wind_field.gust") /* Gust: */);
            changed |= ui
                .add(egui::DragValue::new(&mut wf.gust_strength).speed(0.15).range(0.0..=30.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_field.turbulence") /* Turbulence: */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut wf.turbulence_strength)
                        .speed(0.1)
                        .range(0.0..=20.0),
                )
                .changed();
            ui.label(t("inspector.wind_field.vorticity") /* Vorticity: */);
            changed |= ui
                .add(egui::DragValue::new(&mut wf.vorticity).speed(0.1).range(0.0..=8.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_field.voxel_m") /* Voxel m: */);
            changed |= ui
                .add(egui::DragValue::new(&mut wf.voxel_size).speed(0.05).range(0.2..=4.0))
                .changed();
            ui.label(t("inspector.wind_field.jacobi") /* Jacobi: */);
            changed |= ui
                .add(egui::DragValue::new(&mut wf.jacobi_iterations).range(0..=12))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_field.mpm_drag") /* MPM Drag: */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut wf.mpm_drag_strength)
                        .speed(0.1)
                        .range(0.0..=15.0),
                )
                .changed();
            ui.label(t("inspector.wind_field.vfx_drag") /* VFX Drag: */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut wf.vfx_drag_strength)
                        .speed(0.1)
                        .range(0.0..=15.0),
                )
                .changed();
        });
        ui.horizontal(|ui| {
            changed |= ui
                .checkbox(&mut wf.chemistry_coupling, t("inspector.wind_field.chemistry_coupling") /* Chemistry Coupling */)
                .changed();
            changed |= ui
                .checkbox(&mut wf.audio_coupling, t("inspector.wind_field.audio_rtpc") /* Audio RTPC */)
                .changed();
        });
        ui.horizontal(|ui| {
            changed |= ui
                .checkbox(&mut wf.show_wind_streaks, t("inspector.wind_field.wind_streaks") /* Wind Streaks */)
                .changed();
            changed |= ui
                .checkbox(&mut wf.debug_draw_vectors, t("inspector.wind_field.debug_vectors") /* Debug Vectors */)
                .changed();
        });

        if changed {
            wf.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("wind_field", &wf)),
                coalesce_key: Some(format!("wind_field:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 52. WindMotorComp ───────────────────────────

struct WindMotorInspector;

impl ComponentInspector for WindMotorInspector {
    fn type_id(&self) -> &'static str {
        "wind_motor"
    }
    fn title(&self) -> &'static str {
        "Wind Motor"
    }
    fn icon(&self) -> &'static str {
        "🌀"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("wind_motor")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("wind_motor", &engine_wind::WindMotorComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("wind_motor")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut wm) = bp.get_comp::<engine_wind::WindMotorComp>("wind_motor") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut wm.enabled, t("common.enabled") /* Enabled */).changed();
            changed |= ui
                .checkbox(&mut wm.auto_wake_from_motion, t("inspector.wind_motor.auto_wake") /* Auto Wake */)
                .changed();
        });
        let motor_kind_lbl = |k: engine_wind::WindMotorKind| -> &'static str {
            match k {
                engine_wind::WindMotorKind::Directional => t("inspector.wind_motor.directional") /* Directional */,
                engine_wind::WindMotorKind::Omni => t("inspector.wind_motor.omni") /* Omni */,
                engine_wind::WindMotorKind::Vortex => t("inspector.wind_motor.vortex") /* Vortex */,
                engine_wind::WindMotorKind::Wake => t("inspector.wind_motor.wake") /* Wake */,
                engine_wind::WindMotorKind::ThermalUpdraft => t("inspector.wind_motor.thermalupdraft") /* ThermalUpdraft */,
                engine_wind::WindMotorKind::SplineFlow => t("inspector.wind_motor.splineflow") /* SplineFlow */,
            }
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_motor.kind") /* Kind: */);
            egui::ComboBox::from_id_salt(format!("wind_motor_kind_{}", id.0))
                .selected_text(motor_kind_lbl(wm.kind))
                .show_ui(ui, |ui| {
                    for k in [
                        engine_wind::WindMotorKind::Directional,
                        engine_wind::WindMotorKind::Omni,
                        engine_wind::WindMotorKind::Vortex,
                        engine_wind::WindMotorKind::Wake,
                        engine_wind::WindMotorKind::ThermalUpdraft,
                        engine_wind::WindMotorKind::SplineFlow,
                    ] {
                        if ui
                            .selectable_value(&mut wm.kind, k, motor_kind_lbl(k))
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_motor.strength") /* Strength: */);
            changed |= ui
                .add(egui::DragValue::new(&mut wm.strength).speed(0.25).range(-80.0..=80.0))
                .changed();
            ui.label(t("inspector.wind_motor.falloff") /* Falloff: */);
            changed |= ui
                .add(egui::DragValue::new(&mut wm.falloff_exp).speed(0.05).range(0.2..=6.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_motor.dir") /* Dir: */);
            for c in 0..3 {
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut wm.direction[c])
                            .speed(0.05)
                            .range(-1.0..=1.0),
                    )
                    .changed();
            }
        });
        match &mut wm.shape {
            engine_wind::WindMotorShape::Sphere { radius } => {
                ui.horizontal(|ui| {
                    ui.label(t("inspector.wind_motor.sphere_radius") /* Sphere Radius: */);
                    changed |= ui
                        .add(egui::DragValue::new(radius).speed(0.1).range(0.15..=60.0))
                        .changed();
                });
            }
            engine_wind::WindMotorShape::Box { half_extents } => {
                ui.horizontal(|ui| {
                    ui.label(t("inspector.wind_motor.box_halfext") /* Box HalfExt: */);
                    for v in half_extents.iter_mut() {
                        changed |= ui
                            .add(egui::DragValue::new(v).speed(0.1).range(0.15..=60.0))
                            .changed();
                    }
                });
            }
            engine_wind::WindMotorShape::Cylinder { radius, height } => {
                ui.horizontal(|ui| {
                    ui.label(t("inspector.wind_motor.cyl_r") /* Cyl R: */);
                    changed |= ui
                        .add(egui::DragValue::new(radius).speed(0.1).range(0.15..=60.0))
                        .changed();
                    ui.label(t("inspector.wind_motor.h") /* H: */);
                    changed |= ui
                        .add(egui::DragValue::new(height).speed(0.1).range(0.2..=80.0))
                        .changed();
                });
            }
            engine_wind::WindMotorShape::Capsule {
                radius,
                half_height,
            } => {
                ui.horizontal(|ui| {
                    ui.label(t("inspector.wind_motor.cap_r") /* Cap R: */);
                    changed |= ui
                        .add(egui::DragValue::new(radius).speed(0.1).range(0.15..=40.0))
                        .changed();
                    ui.label(t("inspector.wind_motor.hh") /* HH: */);
                    changed |= ui
                        .add(egui::DragValue::new(half_height).speed(0.1).range(0.0..=40.0))
                        .changed();
                });
            }
        }
        if wm.kind == engine_wind::WindMotorKind::Vortex {
            ui.horizontal(|ui| {
                ui.label(t("inspector.wind_motor.inward") /* Inward: */);
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut wm.vortex_inward_pull)
                            .speed(0.05)
                            .range(-2.0..=2.0),
                    )
                    .changed();
                ui.label(t("inspector.wind_motor.updraft") /* Updraft: */);
                changed |= ui
                    .add(
                        egui::DragValue::new(&mut wm.vortex_updraft)
                            .speed(0.05)
                            .range(-2.0..=3.0),
                    )
                    .changed();
            });
        }

        if changed {
            wm.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("wind_motor", &wm)),
                coalesce_key: Some(format!("wind_motor:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── 53. WindResponderComp ───────────────────────────

struct WindResponderInspector;

impl ComponentInspector for WindResponderInspector {
    fn type_id(&self) -> &'static str {
        "wind_responder"
    }
    fn title(&self) -> &'static str {
        "Wind Responder (Foliage)"
    }
    fn icon(&self) -> &'static str {
        "🌿"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("wind_responder")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default()
            .with_set("wind_responder", &engine_wind::WindResponderComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("wind_responder")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut wr) = bp.get_comp::<engine_wind::WindResponderComp>("wind_responder") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut wr.enabled, t("common.enabled") /* Enabled */).changed();
            changed |= ui
                .checkbox(&mut wr.preserve_length, t("inspector.wind_responder.arc_length_fix") /* Arc Length Fix */)
                .changed();
        });
        ui.horizontal(|ui| {
            if ui.small_button(t("inspector.wind_responder.tree") /* Tree */).clicked() {
                wr = engine_wind::WindResponderComp::tree_canopy();
                changed = true;
            }
            if ui.small_button(t("inspector.wind_responder.grass") /* Grass */).clicked() {
                wr = engine_wind::WindResponderComp::grass_tuft();
                changed = true;
            }
            if ui.small_button(t("inspector.wind_responder.lantern") /* Lantern */).clicked() {
                wr = engine_wind::WindResponderComp::lantern_hanging();
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_responder.stiffness") /* Stiffness: */);
            changed |= ui
                .add(egui::DragValue::new(&mut wr.stiffness).speed(0.5).range(1.0..=120.0))
                .changed();
            ui.label(t("inspector.wind_responder.damping") /* Damping: */);
            changed |= ui
                .add(egui::DragValue::new(&mut wr.damping).speed(0.1).range(0.2..=30.0))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_responder.bend") /* Bend: */);
            changed |= ui
                .add(egui::DragValue::new(&mut wr.bend_scale).speed(0.02).range(0.0..=3.0))
                .changed();
            ui.label(t("inspector.wind_responder.flutter") /* Flutter: */);
            changed |= ui
                .add(egui::DragValue::new(&mut wr.flutter_scale).speed(0.01).range(0.0..=1.5))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.wind_responder.height_exp") /* Height Exp: */);
            changed |= ui
                .add(
                    egui::DragValue::new(&mut wr.height_exponent)
                        .speed(0.05)
                        .range(0.5..=5.0),
                )
                .changed();
            changed |= ui
                .checkbox(&mut wr.auto_pivot_bottom, t("inspector.wind_responder.auto_bottom_pivot") /* Auto Bottom Pivot */)
                .changed();
        });

        if changed {
            wr.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("wind_responder", &wr)),
                coalesce_key: Some(format!("wind_responder:{}", id.0)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct VideoSourceInspector;

impl ComponentInspector for VideoSourceInspector {
    fn type_id(&self) -> &'static str {
        "video_source"
    }
    fn title(&self) -> &'static str {
        "Video Source"
    }
    fn icon(&self) -> &'static str {
        "🎞"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("video_source")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("video_source", &VideoSourceComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("video_source")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut vs) = bp.get_comp::<VideoSourceComp>("video_source") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut vs.playing, t("inspector.video_source.playing") /* Playing */).changed();
        ui.horizontal(|ui| {
            ui.label(t("inspector.video_source.target_slot") /* Target Slot: */);
            changed |= ui.text_edit_singleline(&mut vs.target_slot).changed();
        });
        match &mut vs.source {
            VideoSourceKind::ImageSequence { uri_pattern, fps, frame_count, looping } => {
                ui.horizontal(|ui| {
                    ui.label(t("inspector.video_source.pattern") /* Pattern: */);
                    changed |= ui.text_edit_singleline(uri_pattern).changed();
                });
                ui.horizontal(|ui| {
                    ui.label(t("inspector.video_source.frames_fps") /* Frames/FPS: */);
                    changed |= ui.add(egui::DragValue::new(frame_count).range(1..=10000)).changed();
                    changed |= ui.add(egui::DragValue::new(fps).speed(0.5).range(1.0..=120.0)).changed();
                    changed |= ui.checkbox(looping, t("common.loop") /* Loop */).changed();
                });
            }
            VideoSourceKind::AnimatedImage { uri, fps, looping }
            | VideoSourceKind::FfmpegFile { uri, fps, looping } => {
                ui.horizontal(|ui| {
                    ui.label("URI:");
                    changed |= ui.text_edit_singleline(uri).changed();
                });
                ui.horizontal(|ui| {
                    ui.label("FPS:");
                    changed |= ui.add(egui::DragValue::new(fps).speed(0.5).range(1.0..=120.0)).changed();
                    changed |= ui.checkbox(looping, t("common.loop") /* Loop */).changed();
                });
            }
            VideoSourceKind::WebVideoElement { element_id } => {
                ui.horizontal(|ui| {
                    ui.label("DOM ID:");
                    changed |= ui.text_edit_singleline(element_id).changed();
                });
            }
        }
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("video_source", &vs)),
                coalesce_key: Some(format!("video_source:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct CustomRenderPassInspector;

impl ComponentInspector for CustomRenderPassInspector {
    fn type_id(&self) -> &'static str {
        "custom_render_pass"
    }
    fn title(&self) -> &'static str {
        "Custom Render Pass"
    }
    fn icon(&self) -> &'static str {
        "✨"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("custom_render_pass")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("custom_render_pass", &CustomRenderPassComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("custom_render_pass")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut cr) = bp.get_comp::<CustomRenderPassComp>("custom_render_pass") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut cr.enabled, t("common.enabled") /* Enabled */).changed();
        ui.horizontal(|ui| {
            ui.label(t("inspector.custom_render_pass.graph_uri") /* Graph URI: */);
            changed |= ui.text_edit_singleline(&mut cr.graph_uri).changed();
        });
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("custom_render_pass", &cr)),
                coalesce_key: Some(format!("custom_render_pass:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct DynamicSplatInspector;

impl ComponentInspector for DynamicSplatInspector {
    fn type_id(&self) -> &'static str {
        "dynamic_splat"
    }
    fn title(&self) -> &'static str {
        "Dynamic Splat Pool"
    }
    fn icon(&self) -> &'static str {
        "✦"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("dynamic_splat")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("dynamic_splat", &DynamicSplatComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("dynamic_splat")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut ds) = bp.get_comp::<DynamicSplatComp>("dynamic_splat") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut ds.enabled, t("common.enabled") /* Enabled */).changed();
        ui.horizontal(|ui| {
            ui.label(t("inspector.dynamic_splat.capacity") /* Capacity: */);
            changed |= ui.add(egui::DragValue::new(&mut ds.capacity).range(64..=262144)).changed();
        });
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("dynamic_splat", &ds)),
                coalesce_key: Some(format!("dynamic_splat:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── Phase 3: Procedural Nature, Arch & Cable/Cloth ───────────────────────────

struct VegetationInspector;

impl ComponentInspector for VegetationInspector {
    fn type_id(&self) -> &'static str {
        "vegetation"
    }
    fn title(&self) -> &'static str {
        "Procedural Vegetation"
    }
    fn icon(&self) -> &'static str {
        "🌿"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("vegetation")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("vegetation", &engine_splat::VegetationComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("vegetation")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        use engine_splat::{CanopyStyle, VegetationComp, VegetationKind};
        let Some(mut veg) = bp.get_comp::<VegetationComp>("vegetation") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let veg_kind_lbl = |k: VegetationKind| -> &'static str {
            match k {
                VegetationKind::Tree => t("inspector.vegetation.tree") /* Tree */,
                VegetationKind::Bush => t("inspector.vegetation.bush") /* Bush */,
                VegetationKind::GrassTuft => t("inspector.vegetation.grasstuft") /* GrassTuft */,
                VegetationKind::Fern => t("inspector.vegetation.fern") /* Fern */,
                VegetationKind::Flower => t("inspector.vegetation.flower") /* Flower */,
                VegetationKind::SurfaceVine => t("inspector.vegetation.surfacevine") /* SurfaceVine */,
            }
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.vegetation.kind") /* Kind: */);
            egui::ComboBox::from_id_salt(("veg_kind", id.0))
                .selected_text(veg_kind_lbl(veg.kind))
                .show_ui(ui, |ui| {
                    for k in [
                        VegetationKind::Tree,
                        VegetationKind::Bush,
                        VegetationKind::GrassTuft,
                        VegetationKind::Fern,
                        VegetationKind::Flower,
                        VegetationKind::SurfaceVine,
                    ] {
                        changed |= ui.selectable_value(&mut veg.kind, k, veg_kind_lbl(k)).changed();
                    }
                });
        });
        if veg.kind == VegetationKind::Tree {
            let canopy_lbl = |s: CanopyStyle| -> &'static str {
                match s {
                    CanopyStyle::BillowCloud => t("inspector.vegetation.billowcloud") /* BillowCloud */,
                    CanopyStyle::ConiferTiers => t("inspector.vegetation.conifertiers") /* ConiferTiers */,
                    CanopyStyle::WeepingWillow => t("inspector.vegetation.weepingwillow") /* WeepingWillow */,
                    CanopyStyle::PalmFronds => t("inspector.vegetation.palmfronds") /* PalmFronds */,
                }
            };
            ui.horizontal(|ui| {
                ui.label(t("inspector.vegetation.canopy") /* Canopy: */);
                egui::ComboBox::from_id_salt(("veg_canopy", id.0))
                    .selected_text(canopy_lbl(veg.canopy_style))
                    .show_ui(ui, |ui| {
                        for s in [
                            CanopyStyle::BillowCloud,
                            CanopyStyle::ConiferTiers,
                            CanopyStyle::WeepingWillow,
                            CanopyStyle::PalmFronds,
                        ] {
                            changed |= ui.selectable_value(&mut veg.canopy_style, s, canopy_lbl(s)).changed();
                        }
                    });
            });
        }
        changed |= ui.add(egui::Slider::new(&mut veg.height, 0.3..=16.0).text(t("common.height") /* Height */)).changed();
        changed |= ui.add(egui::Slider::new(&mut veg.trunk_radius, 0.02..=1.2).text(t("inspector.vegetation.trunk_r") /* Trunk R */)).changed();
        changed |= ui.add(egui::Slider::new(&mut veg.canopy_radius, 0.2..=8.0).text(t("inspector.vegetation.canopy_r") /* Canopy R */)).changed();
        changed |= ui.add(egui::Slider::new(&mut veg.branch_levels, 1..=4).text(t("inspector.vegetation.branches") /* Branches */)).changed();
        changed |= ui.add(egui::Slider::new(&mut veg.leaf_density, 0.2..=2.5).text(t("inspector.vegetation.leaf_density") /* Leaf Density */)).changed();
        changed |= ui.add(egui::Slider::new(&mut veg.wind_weight, 0.0..=0.5).text(t("inspector.vegetation.wind_sway") /* Wind Sway */)).changed();
        changed |= ui.add(egui::Slider::new(&mut veg.splat_res, 0.03..=0.25).text(t("common.splat_res") /* Splat Res */)).changed();
        ui.horizontal(|ui| {
            ui.label(t("common.seed") /* Seed: */);
            changed |= ui.add(egui::DragValue::new(&mut veg.seed)).changed();
            if ui.small_button("🎲").on_hover_text(t("inspector.vegetation.randomize_seed") /* Randomize seed */).clicked() {
                veg.seed = veg.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                changed = true;
            }
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.vegetation.bark") /* Bark: */);
            changed |= ui.color_edit_button_srgb(&mut veg.bark_color).changed();
            ui.label(t("inspector.vegetation.leaf") /* Leaf: */);
            changed |= ui.color_edit_button_srgb(&mut veg.leaf_color).changed();
            ui.label(t("inspector.vegetation.tip") /* Tip: */);
            changed |= ui.color_edit_button_srgb(&mut veg.leaf_tip_color).changed();
        });
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("vegetation", &veg)),
                coalesce_key: Some(format!("vegetation:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct GeoFormInspector;

impl ComponentInspector for GeoFormInspector {
    fn type_id(&self) -> &'static str {
        "geo_form"
    }
    fn title(&self) -> &'static str {
        "Geological Form"
    }
    fn icon(&self) -> &'static str {
        "🪨"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("geo_form")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("geo_form", &engine_splat::GeoFormComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("geo_form")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        use engine_splat::{GeoFormComp, GeoFormKind};
        let Some(mut geo) = bp.get_comp::<GeoFormComp>("geo_form") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let geo_kind_lbl = |k: GeoFormKind| -> &'static str {
            match k {
                GeoFormKind::LayeredRock => t("inspector.geo_form.layeredrock") /* LayeredRock */,
                GeoFormKind::Boulder => t("inspector.geo_form.boulder") /* Boulder */,
                GeoFormKind::BasaltColumns => t("inspector.geo_form.basaltcolumns") /* BasaltColumns */,
                GeoFormKind::Stalactite => t("inspector.geo_form.stalactite") /* Stalactite */,
                GeoFormKind::Icicle => t("inspector.geo_form.icicle") /* Icicle */,
                GeoFormKind::CrystalCluster => t("inspector.geo_form.crystalcluster") /* CrystalCluster */,
                GeoFormKind::SnowDrift => t("inspector.geo_form.snowdrift") /* SnowDrift */,
                GeoFormKind::Frost => t("inspector.geo_form.frost") /* Frost */,
            }
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.geo_form.kind") /* Kind: */);
            egui::ComboBox::from_id_salt(("geo_kind", id.0))
                .selected_text(geo_kind_lbl(geo.kind))
                .show_ui(ui, |ui| {
                    for k in [
                        GeoFormKind::LayeredRock,
                        GeoFormKind::Boulder,
                        GeoFormKind::BasaltColumns,
                        GeoFormKind::Stalactite,
                        GeoFormKind::Icicle,
                        GeoFormKind::CrystalCluster,
                        GeoFormKind::SnowDrift,
                        GeoFormKind::Frost,
                    ] {
                        changed |= ui.selectable_value(&mut geo.kind, k, geo_kind_lbl(k)).changed();
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.geo_form.size") /* Size: */);
            changed |= drag_vec3(ui, &mut geo.size, 0.05);
        });
        changed |= ui.add(egui::Slider::new(&mut geo.strata_count, 1..=14).text(t("inspector.geo_form.strata_shards") /* Strata / Shards */)).changed();
        changed |= ui.add(egui::Slider::new(&mut geo.detail_noise, 0.0..=0.8).text(t("inspector.geo_form.noise") /* Noise */)).changed();
        changed |= ui.add(egui::Slider::new(&mut geo.facet_sharpness, 0.0..=1.0).text(t("inspector.geo_form.facet") /* Facet */)).changed();
        changed |= ui.add(egui::Slider::new(&mut geo.snow_cap, 0.0..=1.0).text(t("inspector.geo_form.snow_cap") /* Snow Cap */)).changed();
        changed |= ui.add(egui::Slider::new(&mut geo.splat_res, 0.03..=0.25).text(t("common.splat_res") /* Splat Res */)).changed();
        ui.horizontal(|ui| {
            ui.label(t("common.seed") /* Seed: */);
            changed |= ui.add(egui::DragValue::new(&mut geo.seed)).changed();
            ui.label(t("inspector.geo_form.primary") /* Primary: */);
            changed |= ui.color_edit_button_srgb(&mut geo.primary_color).changed();
            ui.label(t("inspector.geo_form.secondary") /* Secondary: */);
            changed |= ui.color_edit_button_srgb(&mut geo.secondary_color).changed();
        });
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("geo_form", &geo)),
                coalesce_key: Some(format!("geo_form:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct ArchBuildInspector;

impl ComponentInspector for ArchBuildInspector {
    fn type_id(&self) -> &'static str {
        "arch_build"
    }
    fn title(&self) -> &'static str {
        "Modular Architecture"
    }
    fn icon(&self) -> &'static str {
        "🏛"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("arch_build")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("arch_build", &engine_splat::ArchBuildComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("arch_build")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        use engine_splat::{ArchBuildComp, ArchKind};
        let Some(mut arch) = bp.get_comp::<ArchBuildComp>("arch_build") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let arch_kind_lbl = |k: ArchKind| -> &'static str {
            match k {
                ArchKind::Stairs => t("inspector.arch_build.stairs") /* Stairs */,
                ArchKind::Arch => t("inspector.arch_build.arch") /* Arch */,
                ArchKind::Pillar => t("inspector.arch_build.pillar") /* Pillar */,
                ArchKind::Fence => t("inspector.arch_build.fence") /* Fence */,
                ArchKind::Roof => t("inspector.arch_build.roof") /* Roof */,
                ArchKind::PipeRun => t("inspector.arch_build.piperun") /* PipeRun */,
                ArchKind::Wall => t("inspector.arch_build.wall") /* Wall */,
            }
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.arch_build.kind") /* Kind: */);
            egui::ComboBox::from_id_salt(("arch_kind", id.0))
                .selected_text(arch_kind_lbl(arch.kind))
                .show_ui(ui, |ui| {
                    for k in [
                        ArchKind::Stairs,
                        ArchKind::Arch,
                        ArchKind::Pillar,
                        ArchKind::Fence,
                        ArchKind::Roof,
                        ArchKind::PipeRun,
                        ArchKind::Wall,
                    ] {
                        changed |= ui.selectable_value(&mut arch.kind, k, arch_kind_lbl(k)).changed();
                    }
                });
        });
        changed |= ui.add(egui::Slider::new(&mut arch.width, 0.3..=16.0).text(t("common.width") /* Width */)).changed();
        changed |= ui.add(egui::Slider::new(&mut arch.height, 0.3..=16.0).text(t("common.height") /* Height */)).changed();
        changed |= ui.add(egui::Slider::new(&mut arch.depth, 0.12..=12.0).text(t("inspector.arch_build.depth") /* Depth */)).changed();
        changed |= ui.add(egui::Slider::new(&mut arch.segments, 2..=28).text(t("inspector.arch_build.segments") /* Segments */)).changed();
        changed |= ui.add(egui::Slider::new(&mut arch.thickness, 0.06..=2.0).text(t("inspector.arch_build.thickness") /* Thickness */)).changed();
        changed |= ui.add(egui::Slider::new(&mut arch.relief_depth, 0.0..=0.15).text(t("inspector.arch_build.relief") /* Relief */)).changed();
        changed |= ui.add(egui::Slider::new(&mut arch.splat_res, 0.03..=0.25).text(t("common.splat_res") /* Splat Res */)).changed();
        ui.horizontal(|ui| {
            ui.label(t("inspector.arch_build.body") /* Body: */);
            changed |= ui.color_edit_button_srgb(&mut arch.primary_color).changed();
            ui.label(t("inspector.arch_build.trim") /* Trim: */);
            changed |= ui.color_edit_button_srgb(&mut arch.trim_color).changed();
        });
        let sockets = arch.compute_sockets();
        let sock_list = sockets.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", ");
        ui.small(tf("inspector.arch_build.k_build_sockets_sockets_count", &[("sockets_count", &sockets.len()), ("sock_list", &sock_list)]) /* K.build Sockets ({sockets_count}): {sock_list} */);
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("arch_build", &arch)),
                coalesce_key: Some(format!("arch_build:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct CableAndClothInspector;

impl ComponentInspector for CableAndClothInspector {
    fn type_id(&self) -> &'static str {
        "cable_cloth"
    }
    fn title(&self) -> &'static str {
        "Cable & Cloth (XPBD)"
    }
    fn icon(&self) -> &'static str {
        "🪢"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("cable_cloth")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("cable_cloth", &engine_splat::CableAndClothComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("cable_cloth")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        use engine_splat::{CableAndClothComp, CableClothKind};
        let Some(mut cc) = bp.get_comp::<CableAndClothComp>("cable_cloth") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let cc_kind_lbl = |k: CableClothKind| -> &'static str {
            match k {
                CableClothKind::HangingRope => t("inspector.cable_cloth.hangingrope") /* HangingRope */,
                CableClothKind::LightString => t("inspector.cable_cloth.lightstring") /* LightString */,
                CableClothKind::Chain => t("inspector.cable_cloth.chain") /* Chain */,
                CableClothKind::Banner => t("inspector.cable_cloth.banner") /* Banner */,
                CableClothKind::Awning => t("inspector.cable_cloth.awning") /* Awning */,
                CableClothKind::Cape => t("inspector.cable_cloth.cape") /* Cape */,
            }
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.cable_cloth.kind") /* Kind: */);
            egui::ComboBox::from_id_salt(("cc_kind", id.0))
                .selected_text(cc_kind_lbl(cc.kind))
                .show_ui(ui, |ui| {
                    for k in [
                        CableClothKind::HangingRope,
                        CableClothKind::LightString,
                        CableClothKind::Chain,
                        CableClothKind::Banner,
                        CableClothKind::Awning,
                        CableClothKind::Cape,
                    ] {
                        changed |= ui.selectable_value(&mut cc.kind, k, cc_kind_lbl(k)).changed();
                    }
                });
        });
        if matches!(
            cc.kind,
            CableClothKind::HangingRope | CableClothKind::LightString | CableClothKind::Chain
        ) {
            ui.horizontal(|ui| {
                ui.label(t("inspector.cable_cloth.start") /* Start: */);
                changed |= drag_vec3(ui, &mut cc.start_pos, 0.05);
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.cable_cloth.end") /* End: */);
                changed |= drag_vec3(ui, &mut cc.end_pos, 0.05);
            });
            changed |= ui.add(egui::Slider::new(&mut cc.radius, 0.01..=0.20).text(t("common.radius") /* Radius */)).changed();
            changed |= ui.add(egui::Slider::new(&mut cc.segments, 4..=64).text(t("inspector.cable_cloth.segments") /* Segments */)).changed();
            if cc.kind == CableClothKind::LightString {
                changed |= ui.add(egui::Slider::new(&mut cc.bulb_count, 1..=24).text(t("inspector.cable_cloth.bulbs") /* Bulbs */)).changed();
                changed |= ui.add(egui::Slider::new(&mut cc.bulb_emissive, 0.0..=2.0).text(t("inspector.cable_cloth.glow") /* Glow */)).changed();
            }
        } else {
            changed |= ui.add(egui::Slider::new(&mut cc.cloth_width, 0.3..=8.0).text(t("common.width") /* Width */)).changed();
            changed |= ui.add(egui::Slider::new(&mut cc.cloth_height, 0.3..=8.0).text(t("common.height") /* Height */)).changed();
        }
        changed |= ui.add(egui::Slider::new(&mut cc.sag, 0.0..=4.0).text(t("inspector.cable_cloth.sag_billow") /* Sag / Billow */)).changed();
        changed |= ui.add(egui::Slider::new(&mut cc.wind_sway, 0.0..=0.4).text(t("inspector.cable_cloth.wind_sway") /* Wind Sway */)).changed();
        changed |= ui.add(egui::Slider::new(&mut cc.splat_res, 0.025..=0.20).text(t("common.splat_res") /* Splat Res */)).changed();
        ui.horizontal(|ui| {
            ui.label(t("inspector.cable_cloth.primary") /* Primary: */);
            changed |= ui.color_edit_button_srgb(&mut cc.primary_color).changed();
            ui.label(t("inspector.cable_cloth.accent") /* Accent: */);
            changed |= ui.color_edit_button_srgb(&mut cc.accent_color).changed();
        });
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("cable_cloth", &cc)),
                coalesce_key: Some(format!("cable_cloth:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct CustomNormalMapInspector;

impl ComponentInspector for CustomNormalMapInspector {
    fn type_id(&self) -> &'static str {
        "custom_normal_map"
    }
    fn title(&self) -> &'static str {
        "Custom Normal Map"
    }
    fn icon(&self) -> &'static str {
        "🗺"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("custom_normal_map")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("custom_normal_map", &CustomNormalMapComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("custom_normal_map")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut comp) = bp.get_comp::<CustomNormalMapComp>("custom_normal_map") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        changed |= ui.checkbox(&mut comp.enabled, t("common.enabled") /* Enabled */).changed();
        ui.horizontal(|ui| {
            ui.label(t("inspector.custom_normal_map.normal_uri") /* Normal URI: */);
            changed |= ui.text_edit_singleline(&mut comp.normal_map_uri).changed();
        });
        ui.horizontal(|ui| {
            ui.label(t("inspector.custom_normal_map.space") /* Space: */);
            egui::ComboBox::from_id_salt(("custom_nrm_space", id.0))
                .selected_text(normal_map_space_label(comp.space))
                .show_ui(ui, |ui| {
                    changed |= ui
                        .selectable_value(
                            &mut comp.space,
                            NormalMapSpace::ObjectSpace,
                            normal_map_space_label(NormalMapSpace::ObjectSpace),
                        )
                        .changed();
                    changed |= ui
                        .selectable_value(
                            &mut comp.space,
                            NormalMapSpace::TangentSpace,
                            normal_map_space_label(NormalMapSpace::TangentSpace),
                        )
                        .changed();
                });
        });
        let proj_kind = match comp.projection {
            NormalMapProjection::PlanarCamera { .. } => 0,
            NormalMapProjection::BoxPlanar { .. } => 1,
            NormalMapProjection::Triplanar { .. } => 2,
        };
        let mut new_proj_kind = proj_kind;
        ui.horizontal(|ui| {
            ui.label(t("inspector.custom_normal_map.projection") /* Projection: */);
            egui::ComboBox::from_id_salt(("custom_nrm_proj", id.0))
                .selected_text(match proj_kind {
                    0 => t("inspector.custom_normal_map.planar_camera") /* Planar Camera */,
                    1 => t("inspector.custom_normal_map.box_planar") /* Box Planar */,
                    _ => t("inspector.custom_normal_map.triplanar") /* Triplanar */,
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut new_proj_kind,
                        0,
                        t("inspector.custom_normal_map.planar_camera") /* Planar Camera */,
                    );
                    ui.selectable_value(
                        &mut new_proj_kind,
                        1,
                        t("inspector.custom_normal_map.box_planar") /* Box Planar */,
                    );
                    ui.selectable_value(
                        &mut new_proj_kind,
                        2,
                        t("inspector.custom_normal_map.triplanar") /* Triplanar */,
                    );
                });
        });
        if new_proj_kind != proj_kind {
            comp.projection = match new_proj_kind {
                0 => NormalMapProjection::PlanarCamera {
                    fov_y_deg: 50.0,
                    aspect: 1.0,
                    ortho: false,
                    uv_scale: 1.0,
                    center_offset: [0.0, 0.0, 0.0],
                },
                1 => NormalMapProjection::BoxPlanar {
                    axis: 2,
                    uv_scale: [1.0, 1.0],
                    uv_offset: [0.0, 0.0],
                },
                _ => NormalMapProjection::Triplanar {
                    tile_scale: 1.0,
                    sharpness: 4.0,
                },
            };
            changed = true;
        }
        ui.horizontal(|ui| {
            ui.label(t("inspector.custom_normal_map.strength") /* Strength: */);
            changed |= ui
                .add(egui::Slider::new(&mut comp.strength, 0.0..=2.0).fixed_decimals(2))
                .changed();
        });
        changed |= ui.checkbox(&mut comp.flip_y, t("inspector.custom_normal_map.flip_green_y_directx") /* Flip Green (-Y / DirectX) */).changed();
        changed |= ui
            .checkbox(&mut comp.align_covariance, t("inspector.custom_normal_map.align_splat_covariance") /* Align Splat Covariance */)
            .changed();
        changed |= ui
            .checkbox(&mut comp.preserve_crisp_normals, t("inspector.custom_normal_map.preserve_crisp_normals") /* Preserve Crisp Normals */)
            .changed();
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("custom_normal_map", &comp)),
                coalesce_key: Some(format!("custom_normal_map:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct SemanticMotionInspector;

impl ComponentInspector for SemanticMotionInspector {
    fn type_id(&self) -> &'static str {
        "semantic_motion"
    }
    fn title(&self) -> &'static str {
        "Semantic Motion (GPU)"
    }
    fn icon(&self) -> &'static str {
        "〜"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("semantic_motion")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("semantic_motion", &SemanticMotionComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("semantic_motion")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut comp) = bp.get_comp::<SemanticMotionComp>("semantic_motion") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut comp.enabled, t("common.enabled") /* Enabled */).changed();
            changed |= ui
                .checkbox(&mut comp.preview_in_edit, t("inspector.semantic_motion.preview_in_edit") /* Preview in Edit */)
                .changed();
        });
        let mut remove_idx = None;
        for (idx, rule) in comp.rules.iter_mut().enumerate() {
            ui.separator();
            ui.horizontal(|ui| {
                ui.strong(tf("inspector.semantic_motion.slot_slot", &[("slot", &rule.slot)]) /* Slot {slot} */);
                changed |= ui
                    .add(egui::DragValue::new(&mut rule.slot).range(0..=15))
                    .changed();
                egui::ComboBox::from_id_salt(("sem_motion_kind", id.0, idx))
                    .selected_text(semantic_motion_kind_label(rule.kind))
                    .show_ui(ui, |ui| {
                        for &kind in &SemanticMotionKind::ALL {
                            if ui
                                .selectable_value(
                                    &mut rule.kind,
                                    kind,
                                    semantic_motion_kind_label(kind),
                                )
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
                if ui.small_button("✕").clicked() {
                    remove_idx = Some(idx);
                }
            });
            ui.horizontal(|ui| {
                ui.label(t("inspector.semantic_motion.amp") /* Amp: */);
                changed |= ui
                    .add(egui::DragValue::new(&mut rule.amplitude).speed(0.005).range(0.0..=2.0))
                    .changed();
                ui.label(t("inspector.semantic_motion.freq") /* Freq: */);
                changed |= ui
                    .add(egui::DragValue::new(&mut rule.frequency).speed(0.05).range(0.0..=12.0))
                    .changed();
                ui.label(t("inspector.semantic_motion.wind") /* Wind: */);
                changed |= ui
                    .add(egui::DragValue::new(&mut rule.wind_coupling).speed(0.05).range(0.0..=4.0))
                    .changed();
            });
        }
        if let Some(idx) = remove_idx {
            comp.rules.remove(idx);
            changed = true;
        }
        if comp.rules.len() < 16 && ui.button(t("inspector.semantic_motion.add_semantic_rule") /* + Add Semantic Rule */).clicked() {
            let next_slot = comp.rules.len() as u8;
            comp.rules.push(SemanticMotionRule::preset_for(
                next_slot,
                format!("Slot {next_slot}"),
                SemanticMotionKind::CurlCanopy,
            ));
            changed = true;
        }
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("semantic_motion", &comp)),
                coalesce_key: Some(format!("semantic_motion:{}", id.0)),
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

// ─────────────────────────── WaterBodyComp & BuoyancyComp ───────────────────────────

struct WaterBodyInspector;

impl ComponentInspector for WaterBodyInspector {
    fn type_id(&self) -> &'static str {
        "water_body"
    }
    fn title(&self) -> &'static str {
        "Water Body (Splat / FFT / MPM Waterfall)"
    }
    fn icon(&self) -> &'static str {
        "~"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("water_body")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("water_body", &engine_water::WaterBodyComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("water_body")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut wb) = bp.get_comp::<engine_water::WaterBodyComp>("water_body") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut wb.enabled, t("common.enabled") /* Enabled */).changed();
            changed |= ui.checkbox(&mut wb.enable_splat_spray, t("inspector.water_body.foam_spray") /* Foam & Spray */).changed();
        });
        changed |= ui
            .add(egui::Slider::new(&mut wb.splat_density, 0.25..=2.0).text(t("inspector.water_body.splat_density") /* Splat Density */))
            .changed();

        let water_kind_lbl = |k: engine_water::WaterKind| -> &'static str {
            match k {
                engine_water::WaterKind::Ocean => {
                    t("inspector.water_body.ocean_infinite_cdlod_fft") /* Ocean (Infinite CDLOD + FFT) */
                }
                engine_water::WaterKind::Lake => t("inspector.water_body.lake_basin") /* Lake (Basin) */,
                engine_water::WaterKind::River => {
                    t("inspector.water_body.river_spline3d_flowmap") /* River (Spline3D FlowMap) */
                }
                engine_water::WaterKind::Pond => t("inspector.water_body.pond_canal") /* Pond / Canal */,
                engine_water::WaterKind::Waterfall => {
                    t("inspector.water_body.waterfall_4_stage") /* Waterfall (4-Stage) */
                }
            }
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.water_body.kind") /* Kind: */);
            egui::ComboBox::from_id_salt(format!("water_kind_{}", id.0))
                .selected_text(water_kind_lbl(wb.kind))
                .show_ui(ui, |ui| {
                    for k in engine_water::WaterKind::ALL {
                        if ui.selectable_value(&mut wb.kind, k, water_kind_lbl(k)).changed() {
                            changed = true;
                        }
                    }
                });
        });

        ui.horizontal_wrapped(|ui| {
            ui.label(t("inspector.water_body.preset") /* Preset: */);
            for (lbl, preset) in [
                (t("inspector.water_body.ocean") /* Ocean */, engine_water::WaterMaterialPreset::DeepOcean),
                (t("inspector.water_body.tropical") /* Tropical */, engine_water::WaterMaterialPreset::ClearTropical),
                (t("inspector.water_body.river") /* River */, engine_water::WaterMaterialPreset::AlpineRiver),
                (t("inspector.water_body.night") /* Night */, engine_water::WaterMaterialPreset::NightCanal),
                (t("inspector.water_body.pixel") /* Pixel */, engine_water::WaterMaterialPreset::StylizedPixel),
                (t("inspector.water_body.painterly") /* Painterly */, engine_water::WaterMaterialPreset::PainterlyWatercolor),
            ] {
                if ui.small_button(lbl).clicked() {
                    wb.material = engine_water::WaterMaterial::from_preset(preset);
                    changed = true;
                }
            }
        });

        let water_qual_lbl = |q: engine_water::WaterQualityTier| -> &'static str {
            match q {
                engine_water::WaterQualityTier::Low => t("inspector.water_body.low") /* Low */,
                engine_water::WaterQualityTier::Medium => t("inspector.water_body.medium") /* Medium */,
                engine_water::WaterQualityTier::High => t("inspector.water_body.high") /* High */,
            }
        };
        ui.horizontal(|ui| {
            ui.label(t("inspector.water_body.quality") /* Quality: */);
            egui::ComboBox::from_id_salt(format!("water_qual_{}", id.0))
                .selected_text(water_qual_lbl(wb.quality_tier))
                .show_ui(ui, |ui| {
                    for q in [
                        engine_water::WaterQualityTier::Low,
                        engine_water::WaterQualityTier::Medium,
                        engine_water::WaterQualityTier::High,
                    ] {
                        if ui.selectable_value(&mut wb.quality_tier, q, water_qual_lbl(q)).changed() {
                            changed = true;
                        }
                    }
                });
        });

        changed |= ui
            .add(egui::Slider::new(&mut wb.ocean_spectrum.wind_speed, 0.5..=30.0).text(t("inspector.water_body.fft_wind_m_s") /* FFT Wind (m/s) */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut wb.ocean_spectrum.wave_scale, 0.0..=3.0).text(t("inspector.water_body.wave_scale") /* Wave Scale */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut wb.material.caustics_strength, 0.0..=3.0).text(t("inspector.water_body.caustics") /* Caustics */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut wb.material.wet_band_height, 0.0..=1.0).text(t("inspector.water_body.wet_shore_m") /* Wet Shore (m) */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut wb.material.foam_depth, 0.0..=2.0).text(t("inspector.water_body.shore_foam_m") /* Shore Foam (m) */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut wb.material.ssr_strength, 0.0..=1.0).text(t("inspector.water_body.hi_z_ssr") /* Hi-Z SSR */))
            .changed();

        if matches!(wb.kind, engine_water::WaterKind::Lake | engine_water::WaterKind::Pond) {
            ui.horizontal(|ui| {
                ui.label(t("inspector.water_body.size_xz") /* Size XZ: */);
                changed |= ui.add(egui::DragValue::new(&mut wb.size_xz[0]).speed(0.5)).changed();
                changed |= ui.add(egui::DragValue::new(&mut wb.size_xz[1]).speed(0.5)).changed();
                changed |= ui.checkbox(&mut wb.circular, t("inspector.water_body.circular") /* Circular */).changed();
            });
        } else if wb.kind == engine_water::WaterKind::Waterfall {
            changed |= ui
                .add(egui::Slider::new(&mut wb.waterfall.width, 0.5..=32.0).text(t("inspector.water_body.lip_width") /* Lip Width */))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut wb.waterfall.drop_height, 1.0..=64.0).text(t("inspector.water_body.drop_height") /* Drop Height */))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut wb.waterfall.rainbow_strength, 0.0..=1.0).text(t("inspector.water_body.rainbow") /* Rainbow */))
                .changed();
            changed |= ui
                .add(
                    egui::DragValue::new(&mut wb.mpm_fluid_budget)
                        .range(512..=16_384)
                        .speed(128)
                        .prefix(t("inspector.water_body.mpm_budget") /* MPM Budget: */),
                )
                .changed();
        }

        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("water_body", &wb)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct BuoyancyInspector;

impl ComponentInspector for BuoyancyInspector {
    fn type_id(&self) -> &'static str {
        "buoyancy"
    }
    fn title(&self) -> &'static str {
        "Archimedes Buoyancy"
    }
    fn icon(&self) -> &'static str {
        "B"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("buoyancy")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("buoyancy", &engine_water::BuoyancyComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("buoyancy")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        _id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut bc) = bp.get_comp::<engine_water::BuoyancyComp>("buoyancy") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        ui.horizontal(|ui| {
            changed |= ui.checkbox(&mut bc.enabled, t("common.enabled") /* Enabled */).changed();
            changed |= ui.checkbox(&mut bc.emit_wake_particles, t("inspector.buoyancy.kelvin_wake") /* Kelvin Wake */).changed();
        });
        changed |= ui
            .add(egui::Slider::new(&mut bc.mass, 5.0..=2000.0).text(t("inspector.buoyancy.mass_kg") /* Mass (kg) */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut bc.linear_drag, 0.1..=10.0).text(t("inspector.buoyancy.linear_drag") /* Linear Drag */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut bc.flow_coupling, 0.0..=2.0).text(t("inspector.buoyancy.flow_coupling") /* Flow Coupling */))
            .changed();
        if changed {
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("buoyancy", &bc)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct ElementalInspector;

impl ComponentInspector for ElementalInspector {
    fn type_id(&self) -> &'static str {
        "elemental"
    }
    fn title(&self) -> &'static str {
        "Elemental Properties"
    }
    fn icon(&self) -> &'static str {
        "EL"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("elemental")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("elemental", &ElementalComp::preset(ElementType::Default))
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("elemental")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        _id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut el) = bp.get_comp::<ElementalComp>("elemental") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;
        let mut sync_mat_color: Option<[u8; 3]> = None;

        // 1. Primary Element Palette (8 elements with quick preset apply)
        ui.label(
            egui::RichText::new(t("inspector.elemental.primary") /* Primary Element */)
                .size(11.0)
                .strong(),
        );
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::Vec2::new(4.0, 4.0);
            for &elem in &ElementType::ALL {
                let active = el.primary == elem;
                let col = crate::element_debug_panel::elem_color32(elem);
                let btn = egui::Button::new(
                    egui::RichText::new(crate::element_debug_panel::elem_short_label(elem))
                        .size(11.0)
                        .strong()
                        .color(if active {
                            egui::Color32::from_rgb(16, 18, 22)
                        } else {
                            col
                        }),
                )
                .fill(if active { col } else { crate::theme::BG_CARD })
                .stroke(egui::Stroke::new(
                    1.0,
                    col.linear_multiply(if active { 1.0 } else { 0.45 }),
                ));
                if ui.add(btn).clicked() && el.primary != elem {
                    el.set_primary_with_defaults(elem);
                    if el.sync_material_visuals && elem != ElementType::Default {
                        sync_mat_color = Some(elem.color_rgb());
                    }
                    changed = true;
                }
            }
        });

        // 2. Dual-Element Secondary Slot
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(t("inspector.elemental.secondary") /* Secondary Element: */);
            let cur_sec = el.secondary.unwrap_or(ElementType::Default);
            egui::ComboBox::from_id_salt("insp_elem_secondary")
                .selected_text(crate::element_debug_panel::elem_short_label(cur_sec))
                .width(86.0)
                .show_ui(ui, |ui| {
                    for &elem in &ElementType::ALL {
                        let mut sel = cur_sec;
                        if ui
                            .selectable_value(
                                &mut sel,
                                elem,
                                crate::element_debug_panel::elem_short_label(elem),
                            )
                            .clicked()
                        {
                            el.secondary = if elem == ElementType::Default {
                                None
                            } else {
                                Some(elem)
                            };
                            if el.secondary.is_none() {
                                el.secondary_remaining_sec = None;
                            }
                            changed = true;
                        }
                    }
                });
            if el.secondary.is_some() {
                let mut timed = el.secondary_remaining_sec.is_some();
                if ui
                    .checkbox(&mut timed, t("inspector.elemental.timed") /* Timed */)
                    .changed()
                {
                    el.secondary_remaining_sec = if timed { Some(6.0) } else { None };
                    changed = true;
                }
                if let Some(ref mut rem) = el.secondary_remaining_sec {
                    changed |= ui
                        .add(
                            egui::DragValue::new(rem)
                                .range(0.5..=120.0)
                                .speed(0.2)
                                .suffix("s"),
                        )
                        .changed();
                }
            }
        });

        // 3. Core Physical & Structural Trait Pairs (Light/Heavy + Solidified/Consumable + Combustible/Conductive)
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(t("inspector.elemental.weight") /* Weight: */);
            if ui
                .selectable_label(
                    el.weight == WeightClass::Light,
                    t("inspector.elemental.weight_light") /* Light (Wind Sway) */,
                )
                .clicked()
            {
                el.weight = WeightClass::Light;
                changed = true;
            }
            if ui
                .selectable_label(
                    el.weight == WeightClass::Heavy,
                    t("inspector.elemental.weight_heavy") /* Heavy */,
                )
                .clicked()
            {
                el.weight = WeightClass::Heavy;
                changed = true;
            }
        });

        ui.horizontal_wrapped(|ui| {
            changed |= ui
                .checkbox(
                    &mut el.solidified,
                    t("inspector.elemental.solidified") /* Solidified (Indestructible) */,
                )
                .on_hover_text(
                    t("inspector.elemental.solidified_tip") /* Solidified objects are never consumed or destroyed by reactions (burnout, extinguish, explosion). */,
                )
                .changed();
            changed |= ui
                .checkbox(
                    &mut el.combustible,
                    t("inspector.elemental.combustible") /* Combustible */,
                )
                .changed();
            changed |= ui
                .checkbox(
                    &mut el.conductive,
                    t("inspector.elemental.conductive") /* Conductive */,
                )
                .changed();
            changed |= ui
                .checkbox(
                    &mut el.sync_material_visuals,
                    t("inspector.elemental.sync_visuals") /* Sync Splat Color */,
                )
                .changed();
        });

        // 4. Wind Direction Section (highlighted for Wind entities)
        if el.is_wind_source() {
            ui.add_space(4.0);
            egui::Frame::NONE
                .fill(egui::Color32::from_rgba_unmultiplied(124, 238, 198, 18))
                .stroke(egui::Stroke::new(
                    1.0,
                    egui::Color32::from_rgba_unmultiplied(124, 238, 198, 90),
                ))
                .corner_radius(3.0)
                .inner_margin(egui::Margin::symmetric(6, 5))
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(t("inspector.elemental.wind_section") /* Wind Direction & Gust Field */)
                            .size(11.0)
                            .strong()
                            .color(crate::element_debug_panel::elem_color32(ElementType::Wind)),
                    );
                    ui.horizontal(|ui| {
                        ui.label("X:");
                        changed |= ui.add(egui::DragValue::new(&mut el.wind_dir[0]).speed(0.05).range(-1.0..=1.0)).changed();
                        ui.label("Y:");
                        changed |= ui.add(egui::DragValue::new(&mut el.wind_dir[1]).speed(0.05).range(-1.0..=1.0)).changed();
                        ui.label("Z:");
                        changed |= ui.add(egui::DragValue::new(&mut el.wind_dir[2]).speed(0.05).range(-1.0..=1.0)).changed();
                    });
                    ui.horizontal(|ui| {
                        if ui.small_button("+X").clicked() {
                            el.wind_dir = [1.0, 0.0, 0.0];
                            changed = true;
                        }
                        if ui.small_button("-X").clicked() {
                            el.wind_dir = [-1.0, 0.0, 0.0];
                            changed = true;
                        }
                        if ui.small_button("+Z").clicked() {
                            el.wind_dir = [0.0, 0.0, 1.0];
                            changed = true;
                        }
                        if ui.small_button("-Z").clicked() {
                            el.wind_dir = [0.0, 0.0, -1.0];
                            changed = true;
                        }
                    });
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut el.wind_strength, 0.1..=8.0)
                                .text(t("inspector.elemental.wind_strength") /* Wind Strength */),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut el.wind_radius, 0.5..=25.0)
                                .text(t("inspector.elemental.wind_radius") /* Wind Radius */),
                        )
                        .changed();
                });
        }

        // 5. Burn Parameters
        ui.add_space(4.0);
        egui::CollapsingHeader::new(t("inspector.elemental.burn_tuning") /* Burn & Reaction Tuning */)
            .id_salt("insp_elem_tuning")
            .default_open(el.primary == ElementType::Fire || el.combustible)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(t("inspector.elemental.burn_level") /* Burn Lv: */);
                    for lvl in 0u8..=2u8 {
                        if ui.selectable_label(el.burn_level == lvl, format!("Lv.{lvl}")).clicked() {
                            el.burn_level = lvl;
                            changed = true;
                        }
                    }
                    changed |= ui
                        .checkbox(
                            &mut el.fire_self_consumes,
                            t("inspector.elemental.fire_self_consume") /* Self-Consume */,
                        )
                        .changed();
                });
                changed |= ui
                    .add(
                        egui::Slider::new(&mut el.burn_duration_sec, 0.5..=30.0)
                            .text(t("inspector.elemental.burn_duration") /* Burn Duration (s) */),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut el.fire_spread_radius, 0.5..=10.0)
                            .text(t("inspector.elemental.spread_radius") /* Spread Radius (m) */),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut el.conduct_radius, 0.5..=10.0)
                            .text(t("inspector.elemental.conduct_radius") /* Conduct Radius (m) */),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut el.explosion_radius, 1.0..=12.0)
                            .text(t("inspector.elemental.explosion_radius") /* Explosion Radius (m) */),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut el.dip_grant_amount, 0.0..=200.0)
                            .text(t("inspector.elemental.dip_grant") /* Brush Dip Charge */),
                    )
                    .changed();
                if el.primary == ElementType::Earth {
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut el.max_sown_sprouts, 1..=32)
                                .text(t("inspector.elemental.max_sown") /* Max Sown Sprouts */),
                        )
                        .changed();
                }
            });

        // 6. Per-Splat Local Element Zones (for multi-element single Gaussian clouds)
        egui::CollapsingHeader::new(tf(
            "inspector.elemental.splat_zones",
            &[("count", &el.splat_zones.len())],
        ) /* Per-Splat Element Zones ({count}) */)
        .id_salt("insp_elem_splat_zones")
        .default_open(!el.splat_zones.is_empty())
        .show(ui, |ui| {
            let mut remove_idx = None;
            for (idx, z) in el.splat_zones.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    changed |= ui
                        .add(egui::TextEdit::singleline(&mut z.name).desired_width(68.0))
                        .changed();
                    egui::ComboBox::from_id_salt(("insp_elem_zone", idx))
                        .selected_text(crate::element_debug_panel::elem_short_label(z.element))
                        .width(64.0)
                        .show_ui(ui, |ui| {
                            for &e in &ElementType::ALL {
                                changed |= ui
                                    .selectable_value(
                                        &mut z.element,
                                        e,
                                        crate::element_debug_panel::elem_short_label(e),
                                    )
                                    .changed();
                            }
                        });
                    changed |= ui
                        .add(egui::DragValue::new(&mut z.radius).range(0.05..=10.0).speed(0.05).prefix("r:"))
                        .changed();
                    if ui.small_button("×").clicked() {
                        remove_idx = Some(idx);
                    }
                });
                ui.horizontal(|ui| {
                    ui.weak("Local:");
                    changed |= ui.add(egui::DragValue::new(&mut z.local_center[0]).speed(0.05)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut z.local_center[1]).speed(0.05)).changed();
                    changed |= ui.add(egui::DragValue::new(&mut z.local_center[2]).speed(0.05)).changed();
                });
            }
            if let Some(i) = remove_idx {
                el.splat_zones.remove(i);
                changed = true;
            }
            if ui
                .small_button(t("inspector.elemental.add_zone") /* + Add Splat Zone */)
                .clicked()
            {
                let n = el.splat_zones.len() + 1;
                el.splat_zones.push(SplatElementZone {
                    name: format!("Zone{n}"),
                    local_center: [0.0, 0.3, 0.0],
                    radius: 0.45,
                    element: ElementType::Fire,
                });
                changed = true;
            }
        });

        if changed {
            el.sanitize();
            let mut patch = EntityPatch::default().with_set("elemental", &el);
            if let Some(rgb) = sync_mat_color {
                if let Some(mut mat) = bp.get_comp::<PixelMaterialComp>("material") {
                    mat.color = rgb;
                    mat.tint_override = true;
                    mat.emissive_color = el.primary.color_f32();
                    mat.emissive_intensity = el.primary.default_emissive_intensity();
                    patch.set_comp("material", &mat);
                }
            }
            ComponentEditOut {
                patch: Some(patch),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

struct ElementBrushInspector;

impl ComponentInspector for ElementBrushInspector {
    fn type_id(&self) -> &'static str {
        "element_brush"
    }
    fn title(&self) -> &'static str {
        "Elemental Brush"
    }
    fn icon(&self) -> &'static str {
        "BR"
    }
    fn is_present(&self, bp: &EntityBlueprint) -> bool {
        bp.has_comp("element_brush")
    }
    fn add_default(&self, _bp: &EntityBlueprint, _next_kind_id: u16) -> EntityPatch {
        EntityPatch::default().with_set("element_brush", &ElementBrushComp::default())
    }
    fn remove(&self) -> EntityPatch {
        EntityPatch::default().with_remove("element_brush")
    }
    fn draw_body(
        &self,
        ui: &mut egui::Ui,
        _id: EntityId,
        bp: &EntityBlueprint,
        _world_pos: Option<Vec3>,
        _ui_state: &mut InspectorUiState,
    ) -> ComponentEditOut {
        let Some(mut br) = bp.get_comp::<ElementBrushComp>("element_brush") else {
            return ComponentEditOut::default();
        };
        let mut changed = false;

        ui.horizontal(|ui| {
            ui.label(t("inspector.brush.dipped_element") /* Dipped Element: */);
            egui::ComboBox::from_id_salt("insp_brush_dipped")
                .selected_text(crate::element_debug_panel::elem_short_label(br.dipped_element))
                .width(88.0)
                .show_ui(ui, |ui| {
                    for &e in &ElementType::ALL {
                        changed |= ui
                            .selectable_value(
                                &mut br.dipped_element,
                                e,
                                crate::element_debug_panel::elem_short_label(e),
                            )
                            .changed();
                    }
                });
        });

        let bar_col = crate::element_debug_panel::elem_color32(br.dipped_element);
        ui.add(
            egui::ProgressBar::new(br.charge_ratio())
                .fill(bar_col)
                .text(format!("{:.0} / {:.0}", br.charge, br.max_charge)),
        );

        changed |= ui
            .add(egui::Slider::new(&mut br.charge, 0.0..=br.max_charge.max(1.0)).text(t("inspector.brush.charge") /* Charge */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut br.max_charge, 10.0..=500.0).text(t("inspector.brush.max_charge") /* Max Charge */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut br.cast_cost, 1.0..=100.0).text(t("inspector.brush.cast_cost") /* Cast Cost */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut br.dip_range, 1.0..=20.0).text(t("inspector.brush.dip_range") /* Dip Range (m) */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut br.cast_speed, 4.0..=40.0).text(t("inspector.brush.cast_speed") /* Cast Speed */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut br.projectile_count, 1..=12).text(t("inspector.brush.droplets") /* Splat Droplets */))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut br.cast_cooldown_sec, 0.05..=2.0).text(t("inspector.brush.cooldown") /* Cooldown (s) */))
            .changed();
        changed |= ui
            .checkbox(
                &mut br.allow_dip_default,
                t("inspector.brush.allow_dip_default") /* Allow Dipping Default */,
            )
            .changed();

        let mut tip_buf = br.tip_entity_name.clone().unwrap_or_default();
        ui.horizontal(|ui| {
            ui.label(t("inspector.brush.tip_entity") /* Brush Tip Entity: */);
            if ui
                .add(egui::TextEdit::singleline(&mut tip_buf).desired_width(120.0))
                .changed()
            {
                br.tip_entity_name = if tip_buf.trim().is_empty() {
                    None
                } else {
                    Some(tip_buf.trim().to_string())
                };
                changed = true;
            }
        });

        if changed {
            br.sanitize();
            ComponentEditOut {
                patch: Some(EntityPatch::default().with_set("element_brush", &br)),
                ..Default::default()
            }
        } else {
            ComponentEditOut::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn inspector_registry_covers_paint_and_sprite_extrude() {
        let list = registered_component_inspectors();
        assert_eq!(list.len(), 67);
        let ids: HashSet<&str> = list.iter().map(|i| i.type_id()).collect();
        assert_eq!(ids.len(), 67, "all inspector type_ids must be unique");
        assert!(ids.contains("elemental"));
        assert!(ids.contains("element_brush"));
        assert!(ids.contains("water_body"));
        assert!(ids.contains("buoyancy"));
        assert!(ids.contains("custom_normal_map"));
        assert!(ids.contains("semantic_motion"));
        assert!(ids.contains("vegetation"));
        assert!(ids.contains("geo_form"));
        assert!(ids.contains("arch_build"));
        assert!(ids.contains("cable_cloth"));
        assert!(ids.contains("wind_field"));
        assert!(ids.contains("wind_motor"));
        assert!(ids.contains("wind_responder"));
        assert!(ids.contains("splat_paint_layer"));
        assert!(ids.contains("sprite_extrude"));
        assert!(ids.contains("character_controller"));
        assert!(ids.contains("trigger_volume"));
        assert!(ids.contains("nav_grid"));
        assert!(ids.contains("nav_agent"));
        assert!(ids.contains("audio_listener"));
        assert!(ids.contains("audio_source"));
        assert!(ids.contains("audio_room"));
        assert!(ids.contains("audio_bank"));
        assert!(ids.contains("custom_data"));
        assert!(ids.contains("prefab_ref"));
        assert!(ids.contains("collider_layer"));
        assert!(ids.contains("ui_canvas"));
        assert!(ids.contains("volume"));
        assert!(ids.contains("player_input"));
        assert!(ids.contains("vfx_emitter"));
        assert!(ids.contains("ribbon_trail"));
        assert!(ids.contains("surface_material"));
        assert!(ids.contains("virtual_camera"));
        assert!(ids.contains("camera_brain"));
        assert!(ids.contains("sequencer"));
        assert!(ids.contains("material_palette"));

        let bp = EntityBlueprint::default();
        let paint_insp = list.iter().find(|i| i.type_id() == "splat_paint_layer").unwrap();
        assert!(!paint_insp.is_present(&bp));
        let add_p = paint_insp.add_default(&bp, 7);
        assert!(matches!(add_p.components.get("splat_paint_layer"), Some(Some(_))));
        let rem_p = paint_insp.remove();
        assert!(matches!(rem_p.components.get("splat_paint_layer"), Some(None)));

        let sprite_insp = list.iter().find(|i| i.type_id() == "sprite_extrude").unwrap();
        assert!(!sprite_insp.is_present(&bp));
        let add_s = sprite_insp.add_default(&bp, 11);
        assert!(matches!(
            add_s.get_patch::<SpriteExtrudeComp>("sprite_extrude"),
            Some(Some(ref s)) if s.outline_group_id == 11
        ));
        let rem_s = sprite_insp.remove();
        assert!(matches!(rem_s.components.get("sprite_extrude"), Some(None)));

        for tid in [
            "character_controller",
            "trigger_volume",
            "nav_grid",
            "nav_agent",
            "audio_listener",
            "audio_source",
            "audio_room",
            "audio_bank",
            "custom_data",
            "prefab_ref",
            "collider_layer",
            "ui_canvas",
            "volume",
            "player_input",
        ] {
            let insp = list.iter().find(|i| i.type_id() == tid).unwrap();
            assert!(matches!(insp.add_default(&bp, 1).components.get(tid), Some(Some(_))));
            assert!(matches!(insp.remove().components.get(tid), Some(None)));
        }
    }
}
