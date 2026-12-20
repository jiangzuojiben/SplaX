//! Spatial query abstraction (`SpatialQueryProvider`) decoupled from `engine-scene`
//! so `engine-script` (L2.5) stays strictly acyclic while `engine-runtime` (L3) injects
//! `WorldSpatialCache`-backed raycast & sphere-cast sweeps with subtree and tag exclusions.

use engine_ecs::components::EntityId;
use engine_ecs::world::GameWorld;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Optional entity/subtree/tag exclusion filter for `ctx.world.raycast` and `ctx.world.sphere_cast`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SpatialCastFilter {
    #[serde(default)]
    pub ignore_entities: Vec<EntityId>,
    #[serde(default)]
    pub ignore_subtrees: Vec<EntityId>,
    #[serde(default)]
    pub ignore_tags: Vec<String>,
}

/// Hit payload returned by `SpatialQueryProvider::raycast` and `sphere_cast`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpatialCastHit {
    pub entity: Option<EntityId>,
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub distance: f32,
}

/// Thread-safe, per-frame spatial query provider injected by `engine-runtime`.
pub trait SpatialQueryProvider: Send + Sync {
    fn raycast(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        filter: &SpatialCastFilter,
    ) -> Option<SpatialCastHit>;

    fn sphere_cast(
        &self,
        origin: [f32; 3],
        dir: [f32; 3],
        max_dist: f32,
        radius: f32,
        filter: &SpatialCastFilter,
    ) -> Option<SpatialCastHit>;
}

/// Factory registered once by `EngineHost` to build a per-frame `SpatialQueryProvider`
/// lazily ONLY when an active script calls `ctx.world.raycast` or `ctx.world.sphere_cast`.
pub type SpatialQueryFactory = Arc<dyn Fn(&GameWorld) -> Arc<dyn SpatialQueryProvider> + Send + Sync>;
