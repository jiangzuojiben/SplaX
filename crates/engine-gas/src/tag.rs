use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Hierarchical dot-separated gameplay tag (e.g. `"State.Debuff.Stun"`, `"Cooldown.GravitySlam"`).
/// Matching follows Unreal `FGameplayTag::MatchesTag` semantics:
/// `"State.Debuff.Stun"` matches `"State.Debuff"` and `"State"`, while `"State.Debuff2"` does NOT match `"State.Debuff"`.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(transparent)]
pub struct GameplayTag(pub String);

impl GameplayTag {
    pub fn new(tag: impl Into<String>) -> Self {
        Self(tag.into().trim().to_string())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns true if `self` is equal to `parent_or_same` or is a hierarchical child of it.
    pub fn matches(&self, parent_or_same: &GameplayTag) -> bool {
        Self::matches_str(self.0.as_str(), parent_or_same.0.as_str())
    }

    /// Zero-allocation hierarchical dot-boundary match check on raw tag strings.
    pub fn matches_str(candidate: &str, parent_or_same: &str) -> bool {
        if candidate.is_empty() || parent_or_same.is_empty() {
            return false;
        }
        if candidate == parent_or_same {
            return true;
        }
        candidate.len() > parent_or_same.len()
            && candidate.as_bytes().get(parent_or_same.len()) == Some(&b'.')
            && candidate.starts_with(parent_or_same)
    }

    pub fn matches_exact(&self, other: &GameplayTag) -> bool {
        !self.0.is_empty() && self.0 == other.0
    }
}

impl From<&str> for GameplayTag {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for GameplayTag {
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

/// Declarative Unreal-style tag query supporting `all_of`, `any_of`, and `none_of` predicates.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct TagQuery {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub all_of: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub any_of: Vec<GameplayTag>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub none_of: Vec<GameplayTag>,
}

/// Reference-counted container tracking loose tags, GameplayEffect-granted tags, and
/// GameplayAbility-owned tags separately so overlapping sources never prematurely clear a shared tag.
#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
pub struct GameplayTagContainer {
    #[serde(default)]
    loose: BTreeMap<String, u32>,
    #[serde(default)]
    effect_granted: BTreeMap<String, u32>,
    #[serde(default)]
    ability_owned: BTreeMap<String, u32>,
}

impl GameplayTagContainer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.loose.clear();
        self.effect_granted.clear();
        self.ability_owned.clear();
    }

    pub fn add_loose_tag(&mut self, tag: &GameplayTag) {
        inc_tag(&mut self.loose, tag);
    }

    pub fn remove_loose_tag(&mut self, tag: &GameplayTag) {
        dec_tag(&mut self.loose, tag);
    }

    pub fn set_loose_tag_count(&mut self, tag: &GameplayTag, count: u32) {
        if tag.is_empty() {
            return;
        }
        if count == 0 {
            self.loose.remove(tag.as_str());
        } else {
            self.loose.insert(tag.0.clone(), count);
        }
    }

    pub fn add_effect_tags(&mut self, tags: &[GameplayTag]) {
        for t in tags {
            inc_tag(&mut self.effect_granted, t);
        }
    }

    pub fn remove_effect_tags(&mut self, tags: &[GameplayTag]) {
        for t in tags {
            dec_tag(&mut self.effect_granted, t);
        }
    }

    pub fn add_ability_tags(&mut self, tags: &[GameplayTag]) {
        for t in tags {
            inc_tag(&mut self.ability_owned, t);
        }
    }

    pub fn remove_ability_tags(&mut self, tags: &[GameplayTag]) {
        for t in tags {
            dec_tag(&mut self.ability_owned, t);
        }
    }

    /// Hierarchical check: true if any active tag in the container matches `tag` (same or descendant).
    pub fn has_tag(&self, tag: &GameplayTag) -> bool {
        if tag.is_empty() {
            return false;
        }
        let target = tag.as_str();
        self.iter_present_names()
            .any(|name| GameplayTag::matches_str(name, target))
    }

    /// Exact string match check across all buckets.
    pub fn has_tag_exact(&self, tag: &GameplayTag) -> bool {
        if tag.is_empty() {
            return false;
        }
        self.total_count_exact(tag) > 0
    }

    pub fn total_count_exact(&self, tag: &GameplayTag) -> u32 {
        let k = tag.as_str();
        self.loose.get(k).copied().unwrap_or(0)
            + self.effect_granted.get(k).copied().unwrap_or(0)
            + self.ability_owned.get(k).copied().unwrap_or(0)
    }

    pub fn has_all(&self, required: &[GameplayTag]) -> bool {
        required.iter().all(|t| self.has_tag(t))
    }

    pub fn has_any(&self, candidates: &[GameplayTag]) -> bool {
        candidates.iter().any(|t| self.has_tag(t))
    }

    pub fn matches_query(&self, query: &TagQuery) -> bool {
        if !query.all_of.is_empty() && !self.has_all(&query.all_of) {
            return false;
        }
        if !query.any_of.is_empty() && !self.has_any(&query.any_of) {
            return false;
        }
        if !query.none_of.is_empty() && self.has_any(&query.none_of) {
            return false;
        }
        true
    }

    /// Aggregated `(tag_name, total_refcount)` list sorted alphabetically (for Inspector & CLI).
    pub fn all_active_tags(&self) -> Vec<(String, u32)> {
        let mut merged: BTreeMap<String, u32> = BTreeMap::new();
        for map in [&self.loose, &self.effect_granted, &self.ability_owned] {
            for (k, &v) in map {
                if v > 0 {
                    *merged.entry(k.clone()).or_insert(0) += v;
                }
            }
        }
        merged.into_iter().collect()
    }

    fn iter_present_names(&self) -> impl Iterator<Item = &str> {
        self.loose
            .iter()
            .chain(self.effect_granted.iter())
            .chain(self.ability_owned.iter())
            .filter(|&(_, &cnt)| cnt > 0)
            .map(|(k, _)| k.as_str())
    }
}

fn inc_tag(map: &mut BTreeMap<String, u32>, tag: &GameplayTag) {
    if tag.is_empty() {
        return;
    }
    *map.entry(tag.0.clone()).or_insert(0) += 1;
}

fn dec_tag(map: &mut BTreeMap<String, u32>, tag: &GameplayTag) {
    if tag.is_empty() {
        return;
    }
    if let Some(cnt) = map.get_mut(tag.as_str()) {
        if *cnt <= 1 {
            map.remove(tag.as_str());
        } else {
            *cnt -= 1;
        }
    }
}
