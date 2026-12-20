//! Physical surface material component, hierarchical surface tag inheritance, and headless resolver traits.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Maximum ancestor traversal hops when expanding surface inheritance (prevents mixed cycles).
pub const MAX_SURFACE_INHERITANCE_DEPTH: usize = 16;

/// Optional physical surface material tag (`type_id = "surface_material"`) for colliders, triggers, and weapons.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SurfaceMaterialComp {
    #[serde(default = "default_surface")]
    pub material: String,
}

fn default_surface() -> String {
    "stone".into()
}

impl Default for SurfaceMaterialComp {
    fn default() -> Self {
        Self {
            material: default_surface(),
        }
    }
}

/// Origin of a resolved surface material query for debugging and telemetry.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceSource {
    CustomProvider,
    ChemistryField,
    SurfaceMaterialComp,
    DestructibleVoxel,
    PixelMaterial,
    TerrainBiome,
    #[default]
    Fallback,
}

/// Result returned by a world surface material query.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SurfaceQueryResult {
    pub material: String,
    pub source: SurfaceSource,
}

impl Default for SurfaceQueryResult {
    fn default() -> Self {
        Self {
            material: "stone".into(),
            source: SurfaceSource::Fallback,
        }
    }
}

/// Headless extension point allowing custom subsystems or games to supply surface tags
/// at arbitrary world positions without coupling `engine-contact` to ECS.
pub trait SurfaceProvider: Send + Sync {
    fn name(&self) -> &str;
    fn resolve_surface(&self, world_pos: [f32; 3], entity_id: Option<u64>) -> Option<String>;
}

/// Canonicalize a surface tag to lowercase trimmed form.
#[inline]
pub fn normalize_surface_tag(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

/// Dual surface tag inheritance resolver supporting BOTH:
/// 1. Explicit `surface_parents` mappings (`"powder_snow" -> "snow"`, `"snow" -> "soft_ground"`), AND
/// 2. Dot-notation hierarchical tags (`"snow.powder.deep" -> "snow.powder" -> "snow"`).
///
/// At each hop, explicit `surface_parents` takes priority over dot-stripping. A visited-set guard
/// and `MAX_SURFACE_INHERITANCE_DEPTH` (16) deterministically break any mixed cycle.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SurfaceHierarchy {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub parents: BTreeMap<String, String>,
}

impl SurfaceHierarchy {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_parent(&mut self, child: impl AsRef<str>, parent: impl AsRef<str>) {
        let c = normalize_surface_tag(child.as_ref());
        let p = normalize_surface_tag(parent.as_ref());
        if !c.is_empty() && !p.is_empty() && c != "*" && c != p {
            self.parents.insert(c, p);
        }
    }

    pub fn merge_from(&mut self, other: &BTreeMap<String, String>) {
        for (c, p) in other {
            self.insert_parent(c, p);
        }
    }

    /// Expand a surface tag into its deterministic ancestor chain `[self, parent1, parent2, ...]`,
    /// excluding `"*"`.
    pub fn expand_chain(&self, surface: &str) -> Vec<String> {
        let mut out = Vec::with_capacity(4);
        let mut cur = normalize_surface_tag(surface);
        if cur.is_empty() || cur == "*" {
            return out;
        }
        for _ in 0..=MAX_SURFACE_INHERITANCE_DEPTH {
            if out.iter().any(|seen| seen == &cur) {
                break;
            }
            let next = self.next_parent(&cur);
            out.push(cur);
            let Some(n) = next else {
                break;
            };
            if n.is_empty() || n == "*" {
                break;
            }
            cur = n;
        }
        out
    }

    /// Return the inheritance distance (`0` = exact match, `1` = direct parent, ...) if `surface`
    /// matches `pattern` (where `pattern` is already normalized and not `"*"`).
    pub fn ancestor_distance(&self, surface: &str, pattern: &str) -> Option<u8> {
        if pattern.is_empty() || pattern == "*" {
            return None;
        }
        let mut cur = normalize_surface_tag(surface);
        if cur.is_empty() || cur == "*" {
            return None;
        }
        let mut visited: Vec<String> = Vec::with_capacity(4);
        for dist in 0..=MAX_SURFACE_INHERITANCE_DEPTH {
            if cur == pattern {
                return Some(dist as u8);
            }
            if visited.iter().any(|seen| seen == &cur) {
                return None;
            }
            let next = self.next_parent(&cur);
            visited.push(cur);
            let n = next?;
            if n.is_empty() || n == "*" {
                return None;
            }
            cur = n;
        }
        None
    }

    fn next_parent(&self, cur: &str) -> Option<String> {
        // Explicit surface_parents takes priority over dot-stripping at every hop.
        if let Some(p) = self.parents.get(cur) {
            let norm = normalize_surface_tag(p);
            if !norm.is_empty() && norm != cur {
                return Some(norm);
            }
        }
        if let Some(dot_idx) = cur.rfind('.') {
            let prefix = &cur[..dot_idx];
            if !prefix.is_empty() {
                return Some(prefix.to_string());
            }
        }
        None
    }
}
