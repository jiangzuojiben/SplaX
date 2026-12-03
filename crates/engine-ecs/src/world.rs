use crate::components::*;
use crate::registry::ComponentData;
use glam::Mat4;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SceneMeta {
    pub name: String,
    pub default_res: f32,
    pub default_palette: Option<String>,
    pub background: [f32; 3],
}

impl Default for SceneMeta {
    fn default() -> Self {
        Self {
            name: "Untitled Scene".to_string(),
            default_res: 0.105,
            default_palette: Some("Endesga-32".to_string()),
            background: [0.11, 0.15, 0.26],
        }
    }
}

fn default_active_true() -> bool {
    true
}

/// Complete serializable blueprint for spawning/cloning/patching an ECS entity using orthogonal components.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct EntityBlueprint {
    #[serde(default)]
    pub id: Option<EntityId>,
    pub name: String,
    #[serde(default = "default_active_true")]
    pub active: bool,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub transform: Transform,
    #[serde(default)]
    pub parent: Option<EntityId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub splat_asset: Option<SplatAssetRefComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sdf: Option<ProceduralSdfComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub csg_group: Option<CsgGroupComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub particle_volume: Option<ParticleVolumeComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cloth: Option<ClothSheetComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material: Option<PixelMaterialComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim: Option<ProceduralAnimComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mpm_body: Option<MpmBodyComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_field: Option<ForceFieldComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub directional_light: Option<DirectionalLightComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_light: Option<PointLightComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spot_light: Option<SpotLightComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rect_light: Option<RectLightComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sky_light: Option<SkyLightComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<CameraComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ability_system: Option<AbilitySystemComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<ScriptComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skeleton: Option<SkeletonComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anim_player: Option<AnimPlayerComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bone_socket: Option<BoneSocketComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain: Option<TerrainComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pcg_world: Option<PcgWorldComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_field: Option<EnvironmentFieldComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub destructible_voxel: Option<DestructibleVoxelComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub splat_paint_layer: Option<SplatPaintLayerComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sprite_extrude: Option<SpriteExtrudeComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_controller: Option<CharacterControllerComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_volume: Option<TriggerVolumeComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nav_grid: Option<NavGridComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nav_agent: Option<NavAgentComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_listener: Option<AudioListenerComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_source: Option<AudioSourceComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_room: Option<AudioRoomComp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_bank: Option<AudioBankComp>,
    /// Optional dynamic tagged component list (merged automatically on spawn so scenes can use
    /// either concise tagged `components: [...]` or flat typed fields interchangeably).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub components: Vec<ComponentData>,
}

impl Default for EntityBlueprint {
    fn default() -> Self {
        Self {
            id: None,
            name: "Entity".to_string(),
            active: true,
            tags: Vec::new(),
            transform: Transform::default(),
            parent: None,
            splat_asset: None,
            sdf: None,
            csg_group: None,
            particle_volume: None,
            cloth: None,
            material: None,
            anim: None,
            mpm_body: None,
            force_field: None,
            directional_light: None,
            point_light: None,
            spot_light: None,
            rect_light: None,
            sky_light: None,
            camera: None,
            ability_system: None,
            script: None,
            skeleton: None,
            anim_player: None,
            bone_socket: None,
            terrain: None,
            pcg_world: None,
            environment_field: None,
            destructible_voxel: None,
            splat_paint_layer: None,
            sprite_extrude: None,
            character_controller: None,
            trigger_volume: None,
            nav_grid: None,
            nav_agent: None,
            audio_listener: None,
            audio_source: None,
            audio_room: None,
            audio_bank: None,
            components: Vec::new(),
        }
    }
}

/// Partial update patch applied to an existing entity (used by CLI `entity patch` & Inspector).
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct EntityPatch {
    pub name: Option<String>,
    pub active: Option<bool>,
    pub tags: Option<Vec<String>>,
    pub transform: Option<Transform>,
    pub parent: Option<Option<EntityId>>,
    pub splat_asset: Option<Option<SplatAssetRefComp>>,
    pub sdf: Option<Option<ProceduralSdfComp>>,
    pub csg_group: Option<Option<CsgGroupComp>>,
    pub particle_volume: Option<Option<ParticleVolumeComp>>,
    pub cloth: Option<Option<ClothSheetComp>>,
    pub material: Option<Option<PixelMaterialComp>>,
    pub anim: Option<Option<ProceduralAnimComp>>,
    pub mpm_body: Option<Option<MpmBodyComp>>,
    pub force_field: Option<Option<ForceFieldComp>>,
    pub directional_light: Option<Option<DirectionalLightComp>>,
    pub point_light: Option<Option<PointLightComp>>,
    pub spot_light: Option<Option<SpotLightComp>>,
    pub rect_light: Option<Option<RectLightComp>>,
    pub sky_light: Option<Option<SkyLightComp>>,
    pub camera: Option<Option<CameraComp>>,
    pub ability_system: Option<Option<AbilitySystemComp>>,
    pub script: Option<Option<ScriptComp>>,
    pub skeleton: Option<Option<SkeletonComp>>,
    pub anim_player: Option<Option<AnimPlayerComp>>,
    pub bone_socket: Option<Option<BoneSocketComp>>,
    pub terrain: Option<Option<TerrainComp>>,
    pub pcg_world: Option<Option<PcgWorldComp>>,
    pub environment_field: Option<Option<EnvironmentFieldComp>>,
    pub destructible_voxel: Option<Option<DestructibleVoxelComp>>,
    pub splat_paint_layer: Option<Option<SplatPaintLayerComp>>,
    pub sprite_extrude: Option<Option<SpriteExtrudeComp>>,
    pub character_controller: Option<Option<CharacterControllerComp>>,
    pub trigger_volume: Option<Option<TriggerVolumeComp>>,
    pub nav_grid: Option<Option<NavGridComp>>,
    pub nav_agent: Option<Option<NavAgentComp>>,
    pub audio_listener: Option<Option<AudioListenerComp>>,
    pub audio_source: Option<Option<AudioSourceComp>>,
    pub audio_room: Option<Option<AudioRoomComp>>,
    pub audio_bank: Option<Option<AudioBankComp>>,
}

/// Lightweight structured summary returned by `query entities` and `scene inspect`.
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct EntitySummary {
    pub id: EntityId,
    pub name: String,
    pub active: bool,
    pub active_in_hierarchy: bool,
    pub tags: Vec<String>,
    pub transform: Transform,
    pub parent: Option<EntityId>,
    pub kind_id: Option<u16>,
    pub components: Vec<String>,
}

/// Authoritative `hecs`-backed ECS world with stable persistent `EntityId` mapping,
/// hierarchy transform & activation propagation, and O(N) lossless Edit<->Play snapshot cloning.
pub struct GameWorld {
    pub meta: SceneMeta,
    pub ecs: hecs::World,
    id_to_entity: HashMap<EntityId, hecs::Entity>,
    order: Vec<EntityId>,
    next_id: u64,
}

impl Default for GameWorld {
    fn default() -> Self {
        Self::new(SceneMeta::default())
    }
}

impl GameWorld {
    pub fn new(meta: SceneMeta) -> Self {
        Self {
            meta,
            ecs: hecs::World::new(),
            id_to_entity: HashMap::new(),
            order: Vec::new(),
            next_id: 1,
        }
    }

    pub fn entity_count(&self) -> usize {
        self.order.len()
    }

    pub fn entity_ids(&self) -> &[EntityId] {
        &self.order
    }

    pub fn hecs_entity(&self, id: EntityId) -> Option<hecs::Entity> {
        self.id_to_entity.get(&id).copied()
    }

    pub fn spawn_blueprint(&mut self, bp: EntityBlueprint) -> EntityId {
        let id = self.spawn_blueprint_deferred(bp);
        self.rebuild_children_and_transforms();
        id
    }

    fn spawn_blueprint_deferred(&mut self, mut bp: EntityBlueprint) -> EntityId {
        if !bp.components.is_empty() {
            let dyn_comps = std::mem::take(&mut bp.components);
            bp.apply_components(dyn_comps);
        }
        let id = match bp.id {
            Some(existing) if !self.id_to_entity.contains_key(&existing) => {
                self.next_id = self.next_id.max(existing.0.saturating_add(1));
                existing
            }
            _ => {
                let id = EntityId(self.next_id);
                self.next_id = self.next_id.saturating_add(1);
                id
            }
        };
        bp.id = Some(id);

        let e = self.ecs.spawn((
            id,
            Name(bp.name),
            Active(bp.active),
            EffectiveActive(bp.active),
            Tags(bp.tags),
            bp.transform,
            GlobalTransform(bp.transform.to_mat4()),
            Children::default(),
        ));
        if let Some(p) = bp.parent {
            let _ = self.ecs.insert_one(e, Parent(p));
        }
        if let Some(sa) = bp.splat_asset {
            let _ = self.ecs.insert_one(e, sa);
        }
        if let Some(sdf) = bp.sdf {
            let _ = self.ecs.insert_one(e, sdf);
        }
        if let Some(cg) = bp.csg_group {
            let _ = self.ecs.insert_one(e, cg);
        }
        if let Some(pv) = bp.particle_volume {
            let _ = self.ecs.insert_one(e, pv);
        }
        if let Some(cloth) = bp.cloth {
            let _ = self.ecs.insert_one(e, cloth);
        }
        if let Some(mat) = bp.material {
            let _ = self.ecs.insert_one(e, mat);
        }
        if let Some(anim) = bp.anim {
            let _ = self.ecs.insert_one(e, anim);
        }
        if let Some(mpm) = bp.mpm_body {
            let _ = self.ecs.insert_one(e, mpm);
        }
        if let Some(ff) = bp.force_field {
            let _ = self.ecs.insert_one(e, ff);
        }
        if let Some(dl) = bp.directional_light {
            let _ = self.ecs.insert_one(e, dl);
        }
        if let Some(pl) = bp.point_light {
            let _ = self.ecs.insert_one(e, pl);
        }
        if let Some(sl) = bp.spot_light {
            let _ = self.ecs.insert_one(e, sl);
        }
        if let Some(rl) = bp.rect_light {
            let _ = self.ecs.insert_one(e, rl);
        }
        if let Some(sky) = bp.sky_light {
            let _ = self.ecs.insert_one(e, sky);
        }
        if let Some(cam) = bp.camera {
            let _ = self.ecs.insert_one(e, cam);
        }
        if let Some(asc) = bp.ability_system {
            let _ = self.ecs.insert_one(e, asc);
        }
        if let Some(sc) = bp.script {
            let _ = self.ecs.insert_one(e, sc);
        }
        if let Some(sk) = bp.skeleton {
            let _ = self.ecs.insert_one(e, sk);
        }
        if let Some(ap) = bp.anim_player {
            let _ = self.ecs.insert_one(e, ap);
        }
        if let Some(bs) = bp.bone_socket {
            let _ = self.ecs.insert_one(e, bs);
        }
        if let Some(tc) = bp.terrain {
            let _ = self.ecs.insert_one(e, tc);
        }
        if let Some(pcg) = bp.pcg_world {
            let _ = self.ecs.insert_one(e, pcg);
        }
        if let Some(ef) = bp.environment_field {
            let _ = self.ecs.insert_one(e, ef);
        }
        if let Some(dv) = bp.destructible_voxel {
            let _ = self.ecs.insert_one(e, dv);
        }
        if let Some(spl) = bp.splat_paint_layer {
            let _ = self.ecs.insert_one(e, spl);
        }
        if let Some(se) = bp.sprite_extrude {
            let _ = self.ecs.insert_one(e, se);
        }
        if let Some(cc) = bp.character_controller {
            let _ = self.ecs.insert_one(e, cc);
        }
        if let Some(tv) = bp.trigger_volume {
            let _ = self.ecs.insert_one(e, tv);
        }
        if let Some(ng) = bp.nav_grid {
            let _ = self.ecs.insert_one(e, ng);
        }
        if let Some(na) = bp.nav_agent {
            let _ = self.ecs.insert_one(e, na);
        }
        if let Some(mut al) = bp.audio_listener {
            al.sanitize();
            let _ = self.ecs.insert_one(e, al);
        }
        if let Some(mut asrc) = bp.audio_source {
            asrc.sanitize();
            let _ = self.ecs.insert_one(e, asrc);
        }
        if let Some(mut ar) = bp.audio_room {
            ar.sanitize();
            let _ = self.ecs.insert_one(e, ar);
        }
        if let Some(mut ab) = bp.audio_bank {
            ab.sanitize();
            let _ = self.ecs.insert_one(e, ab);
        }

        self.id_to_entity.insert(id, e);
        self.order.push(id);
        id
    }

    pub fn despawn(&mut self, id: EntityId) -> Option<EntityBlueprint> {
        let bp = self.export_blueprint(id)?;
        if let Some(e) = self.id_to_entity.remove(&id) {
            let _ = self.ecs.despawn(e);
        }
        self.order.retain(|x| *x != id);
        let orphans: Vec<hecs::Entity> = self
            .order
            .iter()
            .filter_map(|oid| self.id_to_entity.get(oid).copied())
            .filter(|&e| self.ecs.get::<&Parent>(e).map(|p| p.0 == id).unwrap_or(false))
            .collect();
        for oe in orphans {
            let _ = self.ecs.remove_one::<Parent>(oe);
        }
        self.rebuild_children_and_transforms();
        Some(bp)
    }

    pub fn patch_entity(&mut self, id: EntityId, patch: EntityPatch) -> Result<EntityBlueprint, String> {
        let before = self
            .export_blueprint(id)
            .ok_or_else(|| format!("Entity {} not found", id.0))?;
        let e = self.id_to_entity[&id];

        if let Some(name) = patch.name {
            let _ = self.ecs.insert_one(e, Name(name));
        }
        if let Some(active) = patch.active {
            let _ = self.ecs.insert_one(e, Active(active));
        }
        if let Some(tags) = patch.tags {
            let _ = self.ecs.insert_one(e, Tags(tags));
        }
        if let Some(tr) = patch.transform {
            let _ = self.ecs.insert_one(e, tr);
        }
        if let Some(parent_opt) = patch.parent {
            match parent_opt {
                Some(p) if p != id && !self.is_same_or_descendant(p, id) => {
                    let _ = self.ecs.insert_one(e, Parent(p));
                }
                None => {
                    let _ = self.ecs.remove_one::<Parent>(e);
                }
                _ => {}
            }
        }
        apply_opt_comp(&mut self.ecs, e, patch.splat_asset);
        apply_opt_comp(&mut self.ecs, e, patch.sdf);
        apply_opt_comp(&mut self.ecs, e, patch.csg_group);
        apply_opt_comp(&mut self.ecs, e, patch.particle_volume);
        apply_opt_comp(&mut self.ecs, e, patch.cloth);
        apply_opt_comp(&mut self.ecs, e, patch.material);
        apply_opt_comp(&mut self.ecs, e, patch.anim);
        apply_opt_comp(&mut self.ecs, e, patch.mpm_body);
        apply_opt_comp(&mut self.ecs, e, patch.force_field);
        apply_opt_comp(&mut self.ecs, e, patch.directional_light);
        apply_opt_comp(&mut self.ecs, e, patch.point_light);
        apply_opt_comp(&mut self.ecs, e, patch.spot_light);
        apply_opt_comp(&mut self.ecs, e, patch.rect_light);
        apply_opt_comp(&mut self.ecs, e, patch.sky_light);
        apply_opt_comp(&mut self.ecs, e, patch.camera);
        apply_opt_comp(&mut self.ecs, e, patch.ability_system);
        apply_opt_comp(&mut self.ecs, e, patch.script);
        let patch_skeleton = patch.skeleton.map(|opt| {
            opt.map(|mut sk| {
                sk.reset_runtime();
                sk
            })
        });
        let patch_anim_player = patch.anim_player.map(|opt| {
            opt.map(|mut ap| {
                ap.reset_runtime();
                ap
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_skeleton);
        apply_opt_comp(&mut self.ecs, e, patch_anim_player);
        apply_opt_comp(&mut self.ecs, e, patch.bone_socket);
        let patch_terrain = patch.terrain.map(|opt| {
            opt.map(|mut tc| {
                tc.reset_runtime_state();
                tc
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_terrain);
        let patch_pcg = patch.pcg_world.map(|opt| {
            opt.map(|mut pcg| {
                pcg.reset_runtime_state();
                pcg
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_pcg);
        let patch_env = patch.environment_field.map(|opt| {
            opt.map(|mut ef| {
                ef.reset_runtime_state();
                ef
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_env);
        let patch_vox = patch.destructible_voxel.map(|opt| {
            opt.map(|mut dv| {
                dv.reset_runtime_state();
                dv
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_vox);
        apply_opt_comp(&mut self.ecs, e, patch.splat_paint_layer);
        apply_opt_comp(&mut self.ecs, e, patch.sprite_extrude);
        let patch_kcc = patch.character_controller.map(|opt| {
            opt.map(|mut c| {
                c.reset_runtime();
                c
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_kcc);
        let patch_trig = patch.trigger_volume.map(|opt| {
            opt.map(|mut t| {
                t.reset_runtime();
                t
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_trig);
        let patch_nav_grid = patch.nav_grid.map(|opt| {
            opt.map(|mut g| {
                g.reset_runtime();
                g
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_nav_grid);
        let patch_nav_agent = patch.nav_agent.map(|opt| {
            opt.map(|mut a| {
                a.reset_runtime();
                a
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_nav_agent);
        let patch_audio_listener = patch.audio_listener.map(|opt| {
            opt.map(|mut al| {
                al.sanitize();
                al.reset_runtime();
                al
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_audio_listener);
        let patch_audio_source = patch.audio_source.map(|opt| {
            opt.map(|mut asrc| {
                asrc.sanitize();
                asrc.reset_runtime();
                asrc
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_audio_source);
        let patch_audio_room = patch.audio_room.map(|opt| {
            opt.map(|mut ar| {
                ar.sanitize();
                ar.reset_runtime();
                ar
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_audio_room);
        let patch_audio_bank = patch.audio_bank.map(|opt| {
            opt.map(|mut ab| {
                ab.sanitize();
                ab.reset_runtime();
                ab
            })
        });
        apply_opt_comp(&mut self.ecs, e, patch_audio_bank);

        self.rebuild_children_and_transforms();
        Ok(before)
    }

    pub fn export_blueprint(&self, id: EntityId) -> Option<EntityBlueprint> {
        let e = *self.id_to_entity.get(&id)?;
        let name = self.ecs.get::<&Name>(e).map(|n| n.0.clone()).unwrap_or_default();
        let active = self.ecs.get::<&Active>(e).map(|a| a.0).unwrap_or(true);
        let tags = self.ecs.get::<&Tags>(e).map(|t| t.0.clone()).unwrap_or_default();
        let transform = self.ecs.get::<&Transform>(e).map(|t| *t).unwrap_or_default();
        let parent = self.ecs.get::<&Parent>(e).ok().map(|p| p.0);
        let splat_asset = self.ecs.get::<&SplatAssetRefComp>(e).ok().map(|c| (*c).clone());
        let sdf = self.ecs.get::<&ProceduralSdfComp>(e).ok().map(|c| (*c).clone());
        let csg_group = self.ecs.get::<&CsgGroupComp>(e).ok().map(|c| (*c).clone());
        let particle_volume = self.ecs.get::<&ParticleVolumeComp>(e).ok().map(|c| (*c).clone());
        let cloth = self.ecs.get::<&ClothSheetComp>(e).ok().map(|c| (*c).clone());
        let material = self.ecs.get::<&PixelMaterialComp>(e).ok().map(|c| (*c).clone());
        let anim = self.ecs.get::<&ProceduralAnimComp>(e).ok().map(|c| *c);
        let mpm_body = self.ecs.get::<&MpmBodyComp>(e).ok().map(|c| (*c).clone());
        let force_field = self.ecs.get::<&ForceFieldComp>(e).ok().map(|c| (*c).clone());
        let directional_light = self
            .ecs
            .get::<&DirectionalLightComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let point_light = self.ecs.get::<&PointLightComp>(e).ok().map(|c| (*c).clone());
        let spot_light = self.ecs.get::<&SpotLightComp>(e).ok().map(|c| (*c).clone());
        let rect_light = self.ecs.get::<&RectLightComp>(e).ok().map(|c| (*c).clone());
        let sky_light = self.ecs.get::<&SkyLightComp>(e).ok().map(|c| (*c).clone());
        let camera = self.ecs.get::<&CameraComp>(e).ok().map(|c| (*c).clone());
        let ability_system = self
            .ecs
            .get::<&AbilitySystemComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let script = self.ecs.get::<&ScriptComp>(e).ok().map(|c| (*c).clone());
        let skeleton = self.ecs.get::<&SkeletonComp>(e).ok().map(|c| (*c).clone());
        let anim_player = self.ecs.get::<&AnimPlayerComp>(e).ok().map(|c| (*c).clone());
        let bone_socket = self.ecs.get::<&BoneSocketComp>(e).ok().map(|c| (*c).clone());
        let terrain = self.ecs.get::<&TerrainComp>(e).ok().map(|c| (*c).clone());
        let pcg_world = self.ecs.get::<&PcgWorldComp>(e).ok().map(|c| (*c).clone());
        let environment_field = self
            .ecs
            .get::<&EnvironmentFieldComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let destructible_voxel = self
            .ecs
            .get::<&DestructibleVoxelComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let splat_paint_layer = self
            .ecs
            .get::<&SplatPaintLayerComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let sprite_extrude = self
            .ecs
            .get::<&SpriteExtrudeComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let character_controller = self
            .ecs
            .get::<&CharacterControllerComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let trigger_volume = self
            .ecs
            .get::<&TriggerVolumeComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let nav_grid = self
            .ecs
            .get::<&NavGridComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let nav_agent = self
            .ecs
            .get::<&NavAgentComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let audio_listener = self
            .ecs
            .get::<&AudioListenerComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let audio_source = self
            .ecs
            .get::<&AudioSourceComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let audio_room = self
            .ecs
            .get::<&AudioRoomComp>(e)
            .ok()
            .map(|c| (*c).clone());
        let audio_bank = self
            .ecs
            .get::<&AudioBankComp>(e)
            .ok()
            .map(|c| (*c).clone());

        Some(EntityBlueprint {
            id: Some(id),
            name,
            active,
            tags,
            transform,
            parent,
            splat_asset,
            sdf,
            csg_group,
            particle_volume,
            cloth,
            material,
            anim,
            mpm_body,
            force_field,
            directional_light,
            point_light,
            spot_light,
            rect_light,
            sky_light,
            camera,
            ability_system,
            script,
            skeleton,
            anim_player,
            bone_socket,
            terrain,
            pcg_world,
            environment_field,
            destructible_voxel,
            splat_paint_layer,
            sprite_extrude,
            character_controller,
            trigger_volume,
            nav_grid,
            nav_agent,
            audio_listener,
            audio_source,
            audio_room,
            audio_bank,
            components: Vec::new(),
        })
    }

    pub fn is_self_active(&self, id: EntityId) -> bool {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&Active>(e).ok().map(|a| a.0))
            .unwrap_or(true)
    }

    pub fn is_effective_active(&self, id: EntityId) -> bool {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&EffectiveActive>(e).ok().map(|a| a.0))
            .unwrap_or(true)
    }

    pub fn children_of(&self, id: EntityId) -> Vec<EntityId> {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&Children>(e).ok().map(|c| c.0.clone()))
            .unwrap_or_default()
    }

    pub fn parent_of(&self, id: EntityId) -> Option<EntityId> {
        self.id_to_entity
            .get(&id)
            .and_then(|&e| self.ecs.get::<&Parent>(e).ok().map(|p| p.0))
    }

    /// Returns true if this entity's direct parent is a `CsgGroupComp` container.
    pub fn has_csg_group_parent(&self, id: EntityId) -> bool {
        self.parent_of(id)
            .and_then(|pid| self.hecs_entity(pid))
            .map(|pe| self.ecs.get::<&CsgGroupComp>(pe).is_ok())
            .unwrap_or(false)
    }

    /// Returns true if `candidate` is `ancestor` itself or any descendant of `ancestor` (cycle guard).
    pub fn is_same_or_descendant(&self, candidate: EntityId, ancestor: EntityId) -> bool {
        if candidate == ancestor {
            return true;
        }
        let mut cur = candidate;
        for _ in 0..64 {
            let Some(&e) = self.id_to_entity.get(&cur) else {
                break;
            };
            let Ok(p) = self.ecs.get::<&Parent>(e) else {
                break;
            };
            if p.0 == ancestor {
                return true;
            }
            cur = p.0;
        }
        false
    }

    pub fn export_all_blueprints(&self) -> Vec<EntityBlueprint> {
        self.order
            .iter()
            .filter_map(|&id| self.export_blueprint(id))
            .collect()
    }

    /// Exact lossless O(N) clone for Edit -> Play snapshotting.
    /// Clears transient animation runtime caches so Edit-mode Timeline scrubbing never leaks into Play mode.
    pub fn clone_snapshot(&self) -> Self {
        let mut cloned = Self::new(self.meta.clone());
        for mut bp in self.export_all_blueprints() {
            if let Some(ref mut sk) = bp.skeleton {
                sk.reset_runtime();
            }
            if let Some(ref mut ap) = bp.anim_player {
                ap.reset_runtime();
            }
            if let Some(ref mut tc) = bp.terrain {
                tc.reset_runtime_state();
            }
            if let Some(ref mut pcg) = bp.pcg_world {
                pcg.reset_runtime_state();
            }
            if let Some(ref mut ef) = bp.environment_field {
                ef.reset_runtime_state();
            }
            if let Some(ref mut dv) = bp.destructible_voxel {
                dv.reset_runtime_state();
            }
            if let Some(ref mut cc) = bp.character_controller {
                cc.reset_runtime();
            }
            if let Some(ref mut tv) = bp.trigger_volume {
                tv.reset_runtime();
            }
            if let Some(ref mut ng) = bp.nav_grid {
                ng.reset_runtime();
            }
            if let Some(ref mut na) = bp.nav_agent {
                na.reset_runtime();
            }
            if let Some(ref mut al) = bp.audio_listener {
                al.reset_runtime();
            }
            if let Some(ref mut asrc) = bp.audio_source {
                asrc.reset_runtime();
            }
            if let Some(ref mut ar) = bp.audio_room {
                ar.reset_runtime();
            }
            if let Some(ref mut ab) = bp.audio_bank {
                ab.reset_runtime();
            }
            cloned.spawn_blueprint_deferred(bp);
        }
        cloned.next_id = self.next_id;
        cloned.rebuild_children_and_transforms();
        cloned
    }

    pub fn spawn_batch(&mut self, blueprints: impl IntoIterator<Item = EntityBlueprint>) {
        for bp in blueprints {
            self.spawn_blueprint_deferred(bp);
        }
        self.rebuild_children_and_transforms();
    }

    pub fn entity_summary(&self, id: EntityId) -> Option<EntitySummary> {
        let bp = self.export_blueprint(id)?;
        let mut components = vec!["Transform".to_string()];
        if bp.splat_asset.is_some() {
            components.push("SplatAsset".to_string());
        }
        if bp.csg_group.is_some() {
            components.push("CsgGroup".to_string());
        }
        if bp.sdf.is_some() {
            components.push("ProceduralSdf".to_string());
        }
        if bp.particle_volume.is_some() {
            components.push("ParticleVolume".to_string());
        }
        if bp.cloth.is_some() {
            components.push("ClothSheet".to_string());
        }
        if bp.material.is_some() {
            components.push("PixelMaterial".to_string());
        }
        if bp.anim.is_some() {
            components.push("ProceduralAnim".to_string());
        }
        if let Some(ref m) = bp.mpm_body {
            components.push(format!("MpmBody({:?})", m.material));
        }
        if bp.force_field.is_some() {
            components.push("ForceField".to_string());
        }
        if bp.directional_light.is_some() {
            components.push("DirectionalLight".to_string());
        }
        if bp.point_light.is_some() {
            components.push("PointLight".to_string());
        }
        if bp.spot_light.is_some() {
            components.push("SpotLight".to_string());
        }
        if bp.rect_light.is_some() {
            components.push("RectLight".to_string());
        }
        if bp.sky_light.is_some() {
            components.push("SkyLight".to_string());
        }
        if bp.camera.is_some() {
            components.push("Camera".to_string());
        }
        if bp.ability_system.is_some() {
            components.push("AbilitySystem".to_string());
        }
        if bp.script.is_some() {
            components.push("Script".to_string());
        }
        if bp.skeleton.is_some() {
            components.push("Skeleton".to_string());
        }
        if bp.anim_player.is_some() {
            components.push("AnimPlayer".to_string());
        }
        if bp.bone_socket.is_some() {
            components.push("BoneSocket".to_string());
        }
        if bp.terrain.is_some() {
            components.push("Terrain".to_string());
        }
        if bp.pcg_world.is_some() {
            components.push("PcgWorld".to_string());
        }
        if bp.environment_field.is_some() {
            components.push("EnvironmentField".to_string());
        }
        if bp.destructible_voxel.is_some() {
            components.push("DestructibleVoxel".to_string());
        }
        if bp.splat_paint_layer.is_some() {
            components.push("SplatPaintLayer".to_string());
        }
        if bp.sprite_extrude.is_some() {
            components.push("SpriteExtrude".to_string());
        }
        if bp.character_controller.is_some() {
            components.push("CharacterController".to_string());
        }
        if bp.trigger_volume.is_some() {
            components.push("TriggerVolume".to_string());
        }
        if bp.nav_grid.is_some() {
            components.push("NavGrid".to_string());
        }
        if bp.nav_agent.is_some() {
            components.push("NavAgent".to_string());
        }
        if bp.audio_listener.is_some() {
            components.push("AudioListener".to_string());
        }
        if bp.audio_source.is_some() {
            components.push("AudioSource".to_string());
        }
        if bp.audio_room.is_some() {
            components.push("AudioRoom".to_string());
        }
        if bp.audio_bank.is_some() {
            components.push("AudioBank".to_string());
        }
        let kind_id = bp.material.as_ref().map(|m| m.outline_group_id);
        let active_in_hierarchy = self.is_effective_active(id);
        Some(EntitySummary {
            id,
            name: bp.name,
            active: bp.active,
            active_in_hierarchy,
            tags: bp.tags,
            transform: bp.transform,
            parent: bp.parent,
            kind_id,
            components,
        })
    }

    pub fn list_entities(&self, tag_filter: Option<&str>) -> Vec<EntitySummary> {
        self.order
            .iter()
            .filter_map(|&id| self.entity_summary(id))
            .filter(|s| {
                tag_filter
                    .map(|t| s.tags.iter().any(|x| x.eq_ignore_ascii_case(t)))
                    .unwrap_or(true)
            })
            .collect()
    }

    pub fn find_by_kind_id(&self, kind_id: u16) -> Option<EntitySummary> {
        self.order
            .iter()
            .filter_map(|&id| self.entity_summary(id))
            .find(|s| s.kind_id == Some(kind_id))
    }

    /// Recompute `Children` links and propagate `Transform` -> `GlobalTransform` and `Active` -> `EffectiveActive` top-down (cycle-safe).
    pub fn rebuild_children_and_transforms(&mut self) {
        let mut child_map: HashMap<EntityId, Vec<EntityId>> = HashMap::new();
        let mut local_map: HashMap<EntityId, Mat4> = HashMap::new();
        let mut active_map: HashMap<EntityId, bool> = HashMap::new();
        let mut parent_map: HashMap<EntityId, EntityId> = HashMap::new();

        for &id in &self.order {
            if let Some(&e) = self.id_to_entity.get(&id) {
                let local = self
                    .ecs
                    .get::<&Transform>(e)
                    .map(|t| t.to_mat4())
                    .unwrap_or(Mat4::IDENTITY);
                local_map.insert(id, local);
                let act = self.ecs.get::<&Active>(e).map(|a| a.0).unwrap_or(true);
                active_map.insert(id, act);
                if let Ok(p) = self.ecs.get::<&Parent>(e) {
                    if self.id_to_entity.contains_key(&p.0) && p.0 != id {
                        parent_map.insert(id, p.0);
                        child_map.entry(p.0).or_default().push(id);
                    }
                }
            }
        }

        let mut global_map: HashMap<EntityId, Mat4> = HashMap::new();
        let mut eff_active_map: HashMap<EntityId, bool> = HashMap::new();
        for &id in &self.order {
            let mut chain = vec![id];
            let mut cur = id;
            let mut depth = 0;
            while let Some(&p) = parent_map.get(&cur) {
                if depth > 64 || chain.contains(&p) {
                    break;
                }
                chain.push(p);
                cur = p;
                depth += 1;
            }
            let mut m = Mat4::IDENTITY;
            let mut eff_active = true;
            for node in chain.into_iter().rev() {
                if let Some(&lm) = local_map.get(&node) {
                    m *= lm;
                }
                if !active_map.get(&node).copied().unwrap_or(true) {
                    eff_active = false;
                }
            }
            global_map.insert(id, m);
            eff_active_map.insert(id, eff_active);
        }

        for &id in &self.order {
            if let Some(&e) = self.id_to_entity.get(&id) {
                if let Ok(mut g) = self.ecs.get::<&mut GlobalTransform>(e) {
                    g.0 = global_map.get(&id).copied().unwrap_or(Mat4::IDENTITY);
                }
                if let Ok(mut ea) = self.ecs.get::<&mut EffectiveActive>(e) {
                    ea.0 = eff_active_map.get(&id).copied().unwrap_or(true);
                }
                if let Ok(mut ch) = self.ecs.get::<&mut Children>(e) {
                    ch.0 = child_map.remove(&id).unwrap_or_default();
                }
            }
        }
    }
}

fn apply_opt_comp<T: hecs::Component>(ecs: &mut hecs::World, e: hecs::Entity, opt: Option<Option<T>>) {
    if let Some(inner) = opt {
        match inner {
            Some(val) => {
                let _ = ecs.insert_one(e, val);
            }
            None => {
                let _ = ecs.remove_one::<T>(e);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn hierarchy_propagates_global_transform_and_snapshot_is_lossless() {
        let mut world = GameWorld::default();
        let parent = world.spawn_blueprint(EntityBlueprint {
            name: "Parent".into(),
            tags: vec!["root".into()],
            transform: Transform {
                pos: [2.0, 0.0, 0.0],
                ..Default::default()
            },
            ..Default::default()
        });
        let child = world.spawn_blueprint(EntityBlueprint {
            name: "Child".into(),
            tags: vec!["prop".into()],
            transform: Transform {
                pos: [0.0, 3.0, 0.0],
                ..Default::default()
            },
            parent: Some(parent),
            ..Default::default()
        });

        let ce = world.hecs_entity(child).unwrap();
        let g = world.ecs.get::<&GlobalTransform>(ce).unwrap().0;
        let world_pos = g.transform_point3(Vec3::ZERO);
        assert!((world_pos - Vec3::new(2.0, 3.0, 0.0)).length() < 1e-5);

        world
            .patch_entity(
                parent,
                EntityPatch {
                    active: Some(false),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(!world.is_self_active(parent));
        assert!(!world.is_effective_active(parent));
        assert!(world.is_self_active(child));
        assert!(!world.is_effective_active(child));

        world
            .patch_entity(
                parent,
                EntityPatch {
                    active: Some(true),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(world.is_effective_active(child));

        let mut play = world.clone_snapshot();
        play.patch_entity(
            child,
            EntityPatch {
                transform: Some(Transform {
                    pos: [10.0, 0.0, 0.0],
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(world.export_blueprint(child).unwrap().transform.pos, [0.0, 3.0, 0.0]);
        assert_eq!(play.export_blueprint(child).unwrap().transform.pos, [10.0, 0.0, 0.0]);
    }

    #[test]
    fn dynamic_component_registry_and_tagged_components_roundtrip() {
        use crate::registry::{COMPONENT_REGISTRY, ComponentData, ComponentKind, component_meta};

        assert_eq!(COMPONENT_REGISTRY.len(), 34);
        for meta in COMPONENT_REGISTRY {
            let def = ComponentData::default_for(meta.kind);
            assert_eq!(def.kind(), meta.kind);
            assert_eq!(component_meta(meta.kind).type_id, meta.type_id);
            // Verify exact serde_json tag parity + deserialize roundtrip for every registered component!
            let val = serde_json::to_value(&def).expect("serialize ComponentData");
            assert_eq!(
                val["type"].as_str(),
                Some(meta.type_id),
                "COMPONENT_REGISTRY type_id must match ComponentData serde tag for {:?}",
                meta.kind
            );
            let rt: ComponentData =
                serde_json::from_value(val).expect("deserialize ComponentData");
            assert_eq!(rt.kind(), meta.kind);
        }

        // Verify JSON roundtrip of an EntityBlueprint authored with tagged `components: [...]`
        let bp_json = serde_json::json!({
            "name": "TaggedLightCam",
            "components": [
                { "type": "directional_light", "intensity": 1.1, "ambient": 0.28 },
                { "type": "camera", "fov_y_deg": 45.0, "is_primary": true }
            ]
        });
        let bp_parsed: EntityBlueprint =
            serde_json::from_value(bp_json).expect("parse tagged EntityBlueprint");
        let mut world = GameWorld::new(SceneMeta::default());
        let id = world.spawn_blueprint(bp_parsed);
        let exported = world.export_blueprint(id).unwrap();
        assert!(exported.directional_light.is_some());
        assert!(exported.camera.is_some());
        assert!((exported.directional_light.as_ref().unwrap().intensity - 1.1).abs() < 1e-4);
        assert!((exported.camera.as_ref().unwrap().fov_y_deg - 45.0).abs() < 1e-4);
        let comps = exported.to_components();
        assert_eq!(comps.len(), 2);
        assert!(comps.iter().any(|c| c.kind() == ComponentKind::DirectionalLight));
        assert!(comps.iter().any(|c| c.kind() == ComponentKind::Camera));

        // Dynamic remove_component via EntityPatch
        world
            .patch_entity(id, EntityPatch::remove_component(ComponentKind::Camera))
            .unwrap();
        assert!(world.export_blueprint(id).unwrap().camera.is_none());
    }

    #[test]
    fn ability_system_snapshot_isolation_and_serde_strips_runtime_state() {
        use engine_gas::{DurationPolicy, GameplayEffectDef, GameplayTag};
        use std::collections::BTreeMap;

        let mut edit_world = GameWorld::new(SceneMeta::default());
        let hero = edit_world.spawn_blueprint(EntityBlueprint {
            name: "Hero".into(),
            ability_system: Some(AbilitySystemComp::combat_starter(100.0, 50.0, 20.0)),
            script: Some(ScriptComp::default()),
            ..Default::default()
        });

        let play_world = edit_world.clone_snapshot();
        {
            let e = play_world.hecs_entity(hero).unwrap();
            let mut asc = play_world.ecs.get::<&mut AbilitySystemComp>(e).unwrap();
            asc.add_loose_tag(&GameplayTag::new("State.Debuff.Stun"));
            asc.apply_effect(
                GameplayEffectDef {
                    id: "GE.TempBuff".into(),
                    duration_policy: DurationPolicy::Duration(5.0),
                    granted_tags: vec![GameplayTag::new("State.Buff.Haste")],
                    ..Default::default()
                },
                hero.0,
                hero.0,
                None,
                BTreeMap::new(),
                &[],
            );
            assert!(asc.has_tag(&GameplayTag::new("State.Debuff.Stun")));
            assert_eq!(asc.active_effects.len(), 1);
        }

        // Authoritative Edit world must remain completely untouched
        let edit_asc = edit_world.export_blueprint(hero).unwrap().ability_system.unwrap();
        assert!(!edit_asc.has_tag(&GameplayTag::new("State.Debuff.Stun")));
        assert!(edit_asc.active_effects.is_empty());

        // Serializing a blueprint with live Play state strips transient runtime fields via #[serde(skip)]
        let play_bp = play_world.export_blueprint(hero).unwrap();
        let json = serde_json::to_string(&play_bp).unwrap();
        let rt: EntityBlueprint = serde_json::from_str(&json).unwrap();
        let rt_asc = rt.ability_system.unwrap();
        assert!(rt_asc.active_effects.is_empty());
        assert!(rt_asc.active_abilities.is_empty());
    }

    #[test]
    fn animation_components_snapshot_isolation_and_patch_reset() {
        use engine_anim::{AnimClip, AnimPlayerComp, BoneDef, BoneTrack, Easing, Keyframe, SkeletonComp, SkeletonRig};

        let mut edit_world = GameWorld::new(SceneMeta::default());
        let rig = SkeletonRig {
            name: "Puppet".into(),
            bones: vec![BoneDef {
                name: "Root".into(),
                parent: None,
                rest_pos: [0.0, 1.0, 0.0],
                ..Default::default()
            }],
            ..Default::default()
        };
        let clip = AnimClip {
            name: "Idle".into(),
            duration: 1.0,
            looping: true,
            quantize_fps: None,
            tracks: vec![BoneTrack {
                bone_name: "Root".into(),
                keyframes: vec![
                    Keyframe::pos(0.0, [0.0, 1.0, 0.0], Easing::Linear),
                    Keyframe::pos(1.0, [0.0, 2.0, 0.0], Easing::Linear),
                ],
            }],
            notifies: vec![],
        };
        let id = edit_world.spawn_blueprint(EntityBlueprint {
            name: "RiggedHero".into(),
            skeleton: Some(SkeletonComp {
                rig: rig.clone(),
                ..Default::default()
            }),
            anim_player: Some(AnimPlayerComp {
                clips: vec![clip],
                default_clip: Some("Idle".into()),
                ..Default::default()
            }),
            ..Default::default()
        });

        // Simulate Edit-mode Timeline scrubbing polluting runtime caches on edit_world
        {
            let e = edit_world.hecs_entity(id).unwrap();
            let mut sk = edit_world.ecs.get::<&mut SkeletonComp>(e).unwrap();
            let mut ap = edit_world.ecs.get::<&mut AnimPlayerComp>(e).unwrap();
            ap.scrub_to(Some("Idle"), 0.5, &mut sk, Mat4::IDENTITY).unwrap();
            assert!(ap.runtime_initialized);
            assert!(sk.runtime_initialized);
            assert!((ap.state_time - 0.5).abs() < 1e-5);
        }

        // Entering Play via clone_snapshot MUST reset animation runtime caches cleanly!
        let play_world = edit_world.clone_snapshot();
        let play_bp = play_world.export_blueprint(id).unwrap();
        let play_sk = play_bp.skeleton.unwrap();
        let play_ap = play_bp.anim_player.unwrap();
        assert!(!play_sk.runtime_initialized);
        assert!(play_sk.world_bones.is_empty());
        assert!(!play_ap.runtime_initialized);
        assert_eq!(play_ap.state_time, 0.0);

        // Patching skeleton/anim_player via patch_entity MUST also clear stale runtime caches
        let mut scrubbed_sk = edit_world.export_blueprint(id).unwrap().skeleton.unwrap();
        assert!(scrubbed_sk.runtime_initialized);
        scrubbed_sk.rig.bones.push(BoneDef {
            name: "Head".into(),
            parent: Some(0),
            rest_pos: [0.0, 0.5, 0.0],
            ..Default::default()
        });
        edit_world
            .patch_entity(
                id,
                EntityPatch {
                    skeleton: Some(Some(scrubbed_sk)),
                    ..Default::default()
                },
            )
            .unwrap();
        let patched_sk = edit_world.export_blueprint(id).unwrap().skeleton.unwrap();
        assert!(!patched_sk.runtime_initialized);
        assert!(patched_sk.world_bones.is_empty());
    }

    #[test]
    fn terrain_component_snapshot_isolation_and_patch_reset() {
        use engine_terrain::{TerrainTrailContact, TrailChannel};
        let mut edit_world = GameWorld::new(SceneMeta::default());
        let id = edit_world.spawn_blueprint(EntityBlueprint {
            name: "ValleyTerrain".into(),
            terrain: Some(TerrainComp::default()),
            ..Default::default()
        });
        assert!(
            edit_world
                .entity_summary(id)
                .unwrap()
                .components
                .contains(&"Terrain".to_string())
        );

        // Mutate transient caches & trails on edit_world
        {
            let e = edit_world.hecs_entity(id).unwrap();
            let mut tc = edit_world.ecs.get::<&mut TerrainComp>(e).unwrap();
            tc.ensure_grid();
            tc.add_trail_contact(TerrainTrailContact {
                pos_xz: [0.2, -0.3],
                radius: 0.4,
                strength: 1.0,
                channel: TrailChannel::Print,
                age: 0.0,
                duration: 4.0,
            });
            assert!(tc.cached_grid.is_some());
            assert_eq!(tc.active_trails.len(), 1);
        }

        // clone_snapshot MUST clear transient grid/trails cleanly
        let play_world = edit_world.clone_snapshot();
        let play_tc = play_world.export_blueprint(id).unwrap().terrain.unwrap();
        assert!(play_tc.cached_grid.is_none());
        assert!(play_tc.active_trails.is_empty());

        // patch_entity MUST also clear stale transient caches
        let mut dirty_tc = edit_world.export_blueprint(id).unwrap().terrain.unwrap();
        assert!(dirty_tc.cached_grid.is_some());
        dirty_tc.config.seed = 999;
        edit_world
            .patch_entity(
                id,
                EntityPatch {
                    terrain: Some(Some(dirty_tc)),
                    ..Default::default()
                },
            )
            .unwrap();
        let patched_tc = edit_world.export_blueprint(id).unwrap().terrain.unwrap();
        assert!(patched_tc.cached_grid.is_none());
        assert!(patched_tc.active_trails.is_empty());
        assert_eq!(patched_tc.config.seed, 999);
    }

    #[test]
    fn living_world_components_snapshot_isolation_and_patch_reset() {
        let mut edit_world = GameWorld::default();
        let id = edit_world.spawn_blueprint(EntityBlueprint {
            name: "LivingWorldHub".into(),
            pcg_world: Some(PcgWorldComp::default()),
            environment_field: Some(EnvironmentFieldComp::default()),
            destructible_voxel: Some(DestructibleVoxelComp::default()),
            ..Default::default()
        });
        let summary = edit_world.entity_summary(id).unwrap();
        assert!(summary.components.contains(&"PcgWorld".to_string()));
        assert!(summary.components.contains(&"EnvironmentField".to_string()));
        assert!(summary.components.contains(&"DestructibleVoxel".to_string()));

        // Materialize transient runtime caches on edit_world
        {
            let e = edit_world.hecs_entity(id).unwrap();
            edit_world.ecs.get::<&mut PcgWorldComp>(e).unwrap().last_compiled_hash = 0xDEAD_BEEF;
            edit_world.ecs.get::<&mut EnvironmentFieldComp>(e).unwrap().ensure_grid();
            edit_world.ecs.get::<&mut DestructibleVoxelComp>(e).unwrap().ensure_volume();
        }

        // clone_snapshot MUST clear transient caches cleanly
        let snap = edit_world.clone_snapshot();
        let snap_bp = snap.export_blueprint(id).unwrap();
        assert_eq!(snap_bp.pcg_world.unwrap().last_compiled_hash, 0);
        assert!(snap_bp.environment_field.unwrap().runtime_grid.is_none());
        assert!(snap_bp.destructible_voxel.unwrap().cached_volume.is_none());

        // patch_entity MUST also clear stale transient caches
        let bp_dirty = edit_world.export_blueprint(id).unwrap();
        edit_world
            .patch_entity(
                id,
                EntityPatch {
                    pcg_world: Some(bp_dirty.pcg_world),
                    environment_field: Some(bp_dirty.environment_field),
                    destructible_voxel: Some(bp_dirty.destructible_voxel),
                    ..Default::default()
                },
            )
            .unwrap();
        let patched = edit_world.export_blueprint(id).unwrap();
        assert_eq!(patched.pcg_world.unwrap().last_compiled_hash, 0);
        assert!(patched.environment_field.unwrap().runtime_grid.is_none());
        assert!(patched.destructible_voxel.unwrap().cached_volume.is_none());
    }

    #[test]
    fn gameplay_components_snapshot_isolation_and_patch_reset() {
        let mut edit_world = GameWorld::default();
        let id = edit_world.spawn_blueprint(EntityBlueprint {
            name: "GameplayActor".into(),
            character_controller: Some(CharacterControllerComp::default()),
            trigger_volume: Some(TriggerVolumeComp::default()),
            nav_grid: Some(NavGridComp::default()),
            nav_agent: Some(NavAgentComp::default()),
            ..Default::default()
        });
        let summary = edit_world.entity_summary(id).unwrap();
        for name in ["CharacterController", "TriggerVolume", "NavGrid", "NavAgent"] {
            assert!(summary.components.contains(&name.to_string()));
        }

        // Dirty transient runtime states on edit_world
        {
            let e = edit_world.hecs_entity(id).unwrap();
            edit_world.ecs.get::<&mut CharacterControllerComp>(e).unwrap().runtime.grounded = true;
            edit_world.ecs.get::<&mut TriggerVolumeComp>(e).unwrap().runtime.overlapping.insert(99);
            edit_world.ecs.get::<&mut NavGridComp>(e).unwrap().runtime.generation = 42;
            edit_world.ecs.get::<&mut NavAgentComp>(e).unwrap().runtime.patrol_index = 3;
        }

        // clone_snapshot MUST clear all transient runtime states cleanly
        let snap = edit_world.clone_snapshot();
        let sbp = snap.export_blueprint(id).unwrap();
        assert!(!sbp.character_controller.unwrap().runtime.grounded);
        assert!(sbp.trigger_volume.unwrap().runtime.overlapping.is_empty());
        assert_eq!(sbp.nav_grid.unwrap().runtime.generation, 0);
        assert_eq!(sbp.nav_agent.unwrap().runtime.patrol_index, 0);

        // patch_entity MUST also clear stale transient runtime states
        let bp_dirty = edit_world.export_blueprint(id).unwrap();
        edit_world
            .patch_entity(
                id,
                EntityPatch {
                    character_controller: Some(bp_dirty.character_controller),
                    trigger_volume: Some(bp_dirty.trigger_volume),
                    nav_grid: Some(bp_dirty.nav_grid),
                    nav_agent: Some(bp_dirty.nav_agent),
                    ..Default::default()
                },
            )
            .unwrap();
        let patched = edit_world.export_blueprint(id).unwrap();
        assert!(!patched.character_controller.unwrap().runtime.grounded);
        assert!(patched.trigger_volume.unwrap().runtime.overlapping.is_empty());
        assert_eq!(patched.nav_grid.unwrap().runtime.generation, 0);
        assert_eq!(patched.nav_agent.unwrap().runtime.patrol_index, 0);
    }

    #[test]
    fn audio_components_snapshot_isolation_and_patch_reset() {
        let mut edit_world = GameWorld::default();
        let mut bad_src = AudioSourceComp::default();
        bad_src.volume_db = f32::NAN;
        let id = edit_world.spawn_blueprint(EntityBlueprint {
            name: "AudioNode".into(),
            audio_listener: Some(AudioListenerComp::default()),
            audio_source: Some(bad_src),
            audio_room: Some(AudioRoomComp::default()),
            audio_bank: Some(AudioBankComp::default()),
            ..Default::default()
        });
        let summary = edit_world.entity_summary(id).unwrap();
        for name in ["AudioListener", "AudioSource", "AudioRoom", "AudioBank"] {
            assert!(summary.components.contains(&name.to_string()));
        }
        assert!(
            edit_world
                .export_blueprint(id)
                .unwrap()
                .audio_source
                .unwrap()
                .volume_db
                .is_finite()
        );

        // Dirty transient runtime states on edit_world
        {
            let e = edit_world.hecs_entity(id).unwrap();
            edit_world.ecs.get::<&mut AudioListenerComp>(e).unwrap().runtime.registered_in_wwise = true;
            edit_world.ecs.get::<&mut AudioSourceComp>(e).unwrap().runtime.is_playing = true;
            edit_world.ecs.get::<&mut AudioRoomComp>(e).unwrap().runtime.occupant_count = 7;
            edit_world.ecs.get::<&mut AudioBankComp>(e).unwrap().runtime.synced_on_play = true;
        }

        // clone_snapshot MUST clear all transient runtime states
        let snap = edit_world.clone_snapshot();
        let sbp = snap.export_blueprint(id).unwrap();
        assert!(!sbp.audio_listener.unwrap().runtime.registered_in_wwise);
        assert!(!sbp.audio_source.unwrap().runtime.is_playing);
        assert_eq!(sbp.audio_room.unwrap().runtime.occupant_count, 0);
        assert!(!sbp.audio_bank.unwrap().runtime.synced_on_play);

        // patch_entity MUST also clear stale transient runtime states & sanitize NaN
        let mut bp_dirty = edit_world.export_blueprint(id).unwrap();
        bp_dirty.audio_source.as_mut().unwrap().pitch_scale = f32::INFINITY;
        edit_world
            .patch_entity(
                id,
                EntityPatch {
                    audio_listener: Some(bp_dirty.audio_listener),
                    audio_source: Some(bp_dirty.audio_source),
                    audio_room: Some(bp_dirty.audio_room),
                    audio_bank: Some(bp_dirty.audio_bank),
                    ..Default::default()
                },
            )
            .unwrap();
        let patched = edit_world.export_blueprint(id).unwrap();
        assert!(!patched.audio_listener.unwrap().runtime.registered_in_wwise);
        let psrc = patched.audio_source.unwrap();
        assert!(!psrc.runtime.is_playing);
        assert!(psrc.pitch_scale.is_finite());
        assert_eq!(patched.audio_room.unwrap().runtime.occupant_count, 0);
        assert!(!patched.audio_bank.unwrap().runtime.synced_on_play);
    }
}
