//! Agent-Native Strict Validation, Self-Healing Diagnostics & RFC-7396 JSON Merge Patch.
//!
//! Enforces First-Class Failure for Agent/CLI/RPC/MCP/PTC write operations while preserving
//! `ValidationMode::Lenient` backward compatibility when loading legacy or future-plugin scenes.

use crate::components::Transform;
use schemars::JsonSchema;
use schemars::schema::{InstanceType, RootSchema, Schema, SchemaObject, SingleOrVec};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fmt;

/// Controls whether ECS mutations fail fast (`Strict`) or preserve unknown/malformed payloads (`Lenient`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ValidationMode {
    /// Preserve unregistered components into `CustomDataComp` and warn on malformed payloads (disk scene loading).
    Lenient,
    /// Fail atomically with structured `AgentDiagnostic` on unknown components, unknown fields, or invalid types.
    #[default]
    Strict,
}

/// Machine-readable self-healing diagnostic returned to external Agents and Studio's Agent Monitor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct AgentDiagnostic {
    pub code: String,
    pub path: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub did_you_mean: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub remediation: String,
}

impl AgentDiagnostic {
    pub fn new(
        code: impl Into<String>,
        path: impl Into<String>,
        message: impl Into<String>,
        did_you_mean: Vec<String>,
        remediation: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            path: path.into(),
            message: message.into(),
            did_you_mean,
            remediation: remediation.into(),
        }
    }

    pub fn unknown_component(path: impl Into<String>, name: &str, valid_ids: &[&str]) -> Self {
        let suggestions = suggest_closest(name, valid_ids, 4);
        let remediation = if let Some(first) = suggestions.first() {
            format!(
                "Did you mean '{first}'? Call splax_describe(kind='component', name='{first}') to inspect its schema and minimal example."
            )
        } else {
            "Call splax_tool_search(query='<keyword>') or `splax schema dump components` to list registered component type_ids.".to_string()
        };
        Self::new(
            "UNKNOWN_COMPONENT",
            path,
            format!("Component '{name}' is not registered in SplaX ComponentRegistry."),
            suggestions,
            remediation,
        )
    }

    pub fn unknown_field(
        path: impl Into<String>,
        field: &str,
        valid_fields: &[&str],
        component_hint: Option<&str>,
    ) -> Self {
        let suggestions = suggest_closest(field, valid_fields, 4);
        let remediation = match (suggestions.first(), component_hint) {
            (Some(first), Some(comp)) => format!(
                "Replace field '{field}' with '{first}', or call splax_describe(kind='component', name='{comp}') to inspect valid fields."
            ),
            (Some(first), None) => format!("Replace unknown field '{field}' with '{first}'."),
            (None, Some(comp)) => format!(
                "Call splax_describe(kind='component', name='{comp}') to inspect valid fields."
            ),
            (None, None) => format!(
                "Remove unknown field '{field}'. Valid fields: {}",
                valid_fields.join(", ")
            ),
        };
        Self::new(
            "UNKNOWN_FIELD",
            path,
            format!("Unknown field '{field}' is not accepted in strict validation mode."),
            suggestions,
            remediation,
        )
    }

    pub fn invalid_component(
        path: impl Into<String>,
        type_id: &str,
        serde_err: impl fmt::Display,
    ) -> Self {
        Self::new(
            "INVALID_COMPONENT",
            path,
            format!("Malformed payload for component '{type_id}': {serde_err}"),
            Vec::new(),
            format!(
                "Call splax_describe(kind='component', name='{type_id}') to inspect required fields and a minimal valid JSON example."
            ),
        )
    }

    pub fn invalid_transform(path: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(
            "INVALID_TRANSFORM",
            path,
            detail,
            Vec::new(),
            "Ensure pos, rot_deg, and scale contain finite numbers (no NaN/Inf) and non-zero scale axes.",
        )
    }

    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or_else(|_| serde_json::json!({ "code": self.code, "message": self.message }))
    }

    /// Encode with a compact prefix so structured diagnostics survive `Result<_, String>` boundaries.
    pub fn to_tagged_string(&self) -> String {
        let json = serde_json::to_string(self).unwrap_or_default();
        format!("SPLAX_DIAG:{json}")
    }

    /// Recover a structured `AgentDiagnostic` from a tagged error string (if present).
    pub fn parse_tagged_str(s: &str) -> Option<Self> {
        let rest = s.strip_prefix("SPLAX_DIAG:")?;
        serde_json::from_str(rest).ok()
    }
}

impl fmt::Display for AgentDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {} — {}", self.code, self.path, self.message)?;
        if !self.did_you_mean.is_empty() {
            write!(f, " (did you mean: {}?)", self.did_you_mean.join(", "))?;
        }
        if !self.remediation.is_empty() {
            write!(f, " Hint: {}", self.remediation)?;
        }
        Ok(())
    }
}

impl std::error::Error for AgentDiagnostic {}

/// Compute Levenshtein edit distance between two ASCII/UTF-8 strings.
pub fn levenshtein(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(a_chars[i - 1] != b_chars[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

/// Suggest closest candidate identifiers using case-insensitive Levenshtein + substring/prefix scoring.
pub fn suggest_closest(input: &str, candidates: &[&str], max_results: usize) -> Vec<String> {
    if input.is_empty() || candidates.is_empty() || max_results == 0 {
        return Vec::new();
    }
    let needle = input.to_ascii_lowercase();
    let max_dist = (needle.len() / 2).max(2).min(6);
    let mut scored: Vec<(usize, &str)> = candidates
        .iter()
        .copied()
        .filter_map(|cand| {
            let low = cand.to_ascii_lowercase();
            let dist = levenshtein(&needle, &low);
            let contains_bonus = low.contains(&needle) || needle.contains(&low);
            if dist <= max_dist || contains_bonus {
                let rank = if low.starts_with(&needle) || needle.starts_with(&low) {
                    dist.saturating_sub(1)
                } else if contains_bonus {
                    dist.min(max_dist)
                } else {
                    dist + 1
                };
                Some((rank, cand))
            } else {
                None
            }
        })
        .collect();
    scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    scored.dedup_by(|a, b| a.1 == b.1);
    scored
        .into_iter()
        .take(max_results)
        .map(|(_, s)| s.to_string())
        .collect()
}

/// RFC-7396 recursive JSON Merge Patch: updates only specified fields while preserving untouched keys.
/// Setting a key to `null` deletes it from the target object (allowing `Option<T>` clearing).
pub fn apply_merge_patch(target: &mut serde_json::Value, patch: &serde_json::Value) {
    match (target, patch) {
        (serde_json::Value::Object(target_map), serde_json::Value::Object(patch_map)) => {
            for (k, v) in patch_map {
                if v.is_null() {
                    target_map.remove(k);
                } else if let Some(existing) = target_map.get_mut(k) {
                    if existing.is_object() && v.is_object() {
                        apply_merge_patch(existing, v);
                    } else {
                        *existing = v.clone();
                    }
                } else {
                    target_map.insert(k.clone(), v.clone());
                }
            }
        }
        (target_slot, patch_val) => {
            *target_slot = patch_val.clone();
        }
    }
}

/// Validate that a `Transform` contains only finite numbers (and non-zero scale axes).
pub fn validate_transform(tr: &Transform, base_path: &str) -> Result<(), AgentDiagnostic> {
    for (axis, v) in ["x", "y", "z"].iter().zip(tr.pos.iter()) {
        if !v.is_finite() {
            return Err(AgentDiagnostic::invalid_transform(
                format!("{base_path}.pos.{axis}"),
                format!("Transform position.{axis} is non-finite ({v})."),
            ));
        }
    }
    for (axis, v) in ["x", "y", "z"].iter().zip(tr.rot_deg.iter()) {
        if !v.is_finite() {
            return Err(AgentDiagnostic::invalid_transform(
                format!("{base_path}.rot_deg.{axis}"),
                format!("Transform rot_deg.{axis} is non-finite ({v})."),
            ));
        }
    }
    for (axis, v) in ["x", "y", "z"].iter().zip(tr.scale.iter()) {
        if !v.is_finite() {
            return Err(AgentDiagnostic::invalid_transform(
                format!("{base_path}.scale.{axis}"),
                format!("Transform scale.{axis} is non-finite ({v})."),
            ));
        }
        if v.abs() < 1e-6 {
            return Err(AgentDiagnostic::invalid_transform(
                format!("{base_path}.scale.{axis}"),
                format!("Transform scale.{axis} is zero ({v}), which creates degenerate matrices."),
            ));
        }
    }
    Ok(())
}

/// Validate a JSON payload against a `schemars::schema::RootSchema` to catch unknown inner fields
/// while respecting open map schemas (`additionalProperties: true | { ... }`).
pub fn validate_json_unknown_fields(
    root: &RootSchema,
    value: &serde_json::Value,
    base_path: &str,
    component_hint: Option<&str>,
) -> Result<(), AgentDiagnostic> {
    validate_schema_object(root, &root.schema, value, base_path, component_hint, 0)
}

fn resolve_ref<'a>(root: &'a RootSchema, reference: &str) -> Option<&'a SchemaObject> {
    let name = reference
        .strip_prefix("#/definitions/")
        .or_else(|| reference.strip_prefix("#/$defs/"))?;
    match root.definitions.get(name)? {
        Schema::Object(obj) => Some(obj),
        Schema::Bool(_) => None,
    }
}

fn schema_allows_null(schema: &SchemaObject) -> bool {
    match &schema.instance_type {
        Some(SingleOrVec::Single(t)) => **t == InstanceType::Null,
        Some(SingleOrVec::Vec(v)) => v.contains(&InstanceType::Null),
        None => false,
    }
}

fn validate_schema(
    root: &RootSchema,
    schema: &Schema,
    value: &serde_json::Value,
    path: &str,
    component_hint: Option<&str>,
    depth: usize,
) -> Result<(), AgentDiagnostic> {
    match schema {
        Schema::Bool(true) => Ok(()),
        Schema::Bool(false) => Err(AgentDiagnostic::new(
            "VALIDATION_ERROR",
            path,
            "Value is disallowed by schema.",
            Vec::new(),
            "Inspect component schema via splax_describe.",
        )),
        Schema::Object(obj) => {
            validate_schema_object(root, obj, value, path, component_hint, depth)
        }
    }
}

fn validate_schema_object(
    root: &RootSchema,
    schema: &SchemaObject,
    value: &serde_json::Value,
    path: &str,
    component_hint: Option<&str>,
    depth: usize,
) -> Result<(), AgentDiagnostic> {
    if depth > 24 || value.is_null() {
        return Ok(());
    }

    if let Some(ref reference) = schema.reference {
        if let Some(target) = resolve_ref(root, reference) {
            return validate_schema_object(root, target, value, path, component_hint, depth + 1);
        }
        return Ok(());
    }

    if let Some(ref sub) = schema.subschemas {
        if let Some(ref all_of) = sub.all_of {
            // Merge known property sets if all_of combines multiple object schemas (e.g. serde flatten)
            let mut merged_props: BTreeSet<&str> = BTreeSet::new();
            let mut any_open_map = false;
            let mut has_object_clause = false;
            for branch in all_of {
                if let Schema::Object(bobj) = branch {
                    let resolved = bobj
                        .reference
                        .as_deref()
                        .and_then(|r| resolve_ref(root, r))
                        .unwrap_or(bobj);
                    if let Some(ref ov) = resolved.object {
                        if !ov.properties.is_empty() {
                            has_object_clause = true;
                            for k in ov.properties.keys() {
                                merged_props.insert(k.as_str());
                            }
                        }
                        if matches!(
                            ov.additional_properties.as_deref(),
                            Some(Schema::Bool(true)) | Some(Schema::Object(_))
                        ) {
                            any_open_map = true;
                        }
                    }
                }
            }
            if has_object_clause && !any_open_map {
                if let Some(obj_map) = value.as_object() {
                    let valid: Vec<&str> = merged_props.iter().copied().collect();
                    for k in obj_map.keys() {
                        if !merged_props.contains(k.as_str()) {
                            return Err(AgentDiagnostic::unknown_field(
                                format!("{path}.{k}"),
                                k,
                                &valid,
                                component_hint,
                            ));
                        }
                    }
                }
            }
            if all_of.len() == 1 {
                validate_schema(root, &all_of[0], value, path, component_hint, depth + 1)?;
            }
        }

        // For Rust enums (`oneOf` / `anyOf`), find a matching branch and validate its fields.
        let branches = sub.one_of.as_ref().or(sub.any_of.as_ref());
        if let Some(branches) = branches {
            let non_null_branches: Vec<&Schema> = branches
                .iter()
                .filter(|b| match b {
                    Schema::Object(o) => !schema_allows_null(o),
                    _ => true,
                })
                .collect();
            if !non_null_branches.is_empty() {
                if let Some(obj_map) = value.as_object() {
                    // Try to find a branch that matches either externally tagged key or internally tagged discriminator
                    let mut best_err: Option<AgentDiagnostic> = None;
                    let mut any_ok = false;
                    let mut matched_tag_branch: Option<&SchemaObject> = None;

                    for b in &non_null_branches {
                        if let Schema::Object(bo) = b {
                            let resolved = bo
                                .reference
                                .as_deref()
                                .and_then(|r| resolve_ref(root, r))
                                .unwrap_or(bo);
                            if let Some(ref ov) = resolved.object {
                                // Check internally tagged discriminator (const/enum of length 1)
                                let tag_match = ov.properties.iter().any(|(pk, ps)| {
                                    if let (Some(actual), Schema::Object(pso)) = (obj_map.get(pk), ps) {
                                        if let Some(ref ev) = pso.enum_values {
                                            return ev.len() == 1 && &ev[0] == actual;
                                        }
                                        if let Some(ref cv) = pso.const_value {
                                            return cv == actual;
                                        }
                                    }
                                    false
                                });
                                if tag_match {
                                    matched_tag_branch = Some(resolved);
                                    break;
                                }
                                // Check externally tagged single-key match (e.g. { "Sphere": { ... } })
                                if obj_map.len() == 1 && ov.properties.len() == 1 {
                                    if let Some(only_key) = obj_map.keys().next() {
                                        if ov.properties.contains_key(only_key) {
                                            matched_tag_branch = Some(resolved);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if let Some(tb) = matched_tag_branch {
                        return validate_schema_object(root, tb, value, path, component_hint, depth + 1);
                    }

                    for b in &non_null_branches {
                        match validate_schema(root, b, value, path, component_hint, depth + 1) {
                            Ok(()) => {
                                any_ok = true;
                                break;
                            }
                            Err(e) => {
                                if best_err.is_none() {
                                    best_err = Some(e);
                                }
                            }
                        }
                    }
                    if !any_ok {
                        // Collect all known variant keys across branches for helpful did_you_mean
                        let mut union_keys: BTreeSet<&str> = BTreeSet::new();
                        for b in &non_null_branches {
                            if let Schema::Object(bo) = b {
                                let resolved = bo
                                    .reference
                                    .as_deref()
                                    .and_then(|r| resolve_ref(root, r))
                                    .unwrap_or(bo);
                                if let Some(ref ov) = resolved.object {
                                    for k in ov.properties.keys() {
                                        union_keys.insert(k.as_str());
                                    }
                                }
                            }
                        }
                        if !union_keys.is_empty() {
                            let valid: Vec<&str> = union_keys.iter().copied().collect();
                            for k in obj_map.keys() {
                                if !union_keys.contains(k.as_str()) {
                                    return Err(AgentDiagnostic::unknown_field(
                                        format!("{path}.{k}"),
                                        k,
                                        &valid,
                                        component_hint,
                                    ));
                                }
                            }
                        }
                        if let Some(e) = best_err {
                            return Err(e);
                        }
                    }
                }
                return Ok(());
            }
        }
    }

    match value {
        serde_json::Value::Object(obj_map) => {
            if let Some(ref ov) = schema.object {
                let open_map = matches!(
                    ov.additional_properties.as_deref(),
                    Some(Schema::Bool(true)) | Some(Schema::Object(_))
                );
                let has_pattern_props = !ov.pattern_properties.is_empty();

                if !ov.properties.is_empty() && !open_map && !has_pattern_props {
                    let valid_keys: Vec<&str> = ov.properties.keys().map(|s| s.as_str()).collect();
                    for (k, v) in obj_map {
                        if let Some(prop_schema) = ov.properties.get(k) {
                            validate_schema(
                                root,
                                prop_schema,
                                v,
                                &format!("{path}.{k}"),
                                component_hint,
                                depth + 1,
                            )?;
                        } else {
                            return Err(AgentDiagnostic::unknown_field(
                                format!("{path}.{k}"),
                                k,
                                &valid_keys,
                                component_hint,
                            ));
                        }
                    }
                } else if let Some(add_schema) = ov.additional_properties.as_deref() {
                    if matches!(add_schema, Schema::Object(_)) {
                        for (k, v) in obj_map {
                            if let Some(prop_schema) = ov.properties.get(k) {
                                validate_schema(
                                    root,
                                    prop_schema,
                                    v,
                                    &format!("{path}.{k}"),
                                    component_hint,
                                    depth + 1,
                                )?;
                            } else {
                                validate_schema(
                                    root,
                                    add_schema,
                                    v,
                                    &format!("{path}.{k}"),
                                    component_hint,
                                    depth + 1,
                                )?;
                            }
                        }
                    }
                }
            }
        }
        serde_json::Value::Array(items) => {
            if let Some(ref av) = schema.array {
                if let Some(ref item_schema) = av.items {
                    match item_schema {
                        SingleOrVec::Single(s) => {
                            for (idx, item) in items.iter().enumerate() {
                                validate_schema(
                                    root,
                                    s,
                                    item,
                                    &format!("{path}[{idx}]"),
                                    component_hint,
                                    depth + 1,
                                )?;
                            }
                        }
                        SingleOrVec::Vec(schemas) => {
                            for (idx, (item, s)) in items.iter().zip(schemas.iter()).enumerate() {
                                validate_schema(
                                    root,
                                    s,
                                    item,
                                    &format!("{path}[{idx}]"),
                                    component_hint,
                                    depth + 1,
                                )?;
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{CustomDataComp, PointLightComp, ScriptComp, ScriptValue, Transform};
    use crate::world::{EntityBlueprint, EntityPatch, GameWorld};
    use serde_json::json;

    #[test]
    fn strict_spawn_rejects_unknown_component_with_did_you_mean_and_leaves_world_clean() {
        let mut world = GameWorld::default();
        let before = world.entity_count();
        let mut bp = EntityBlueprint {
            name: "TypoLamp".into(),
            ..Default::default()
        };
        bp.components.insert("point_ligh".into(), json!({ "intensity": 2.0 }));

        let err = world
            .try_spawn_blueprint(bp, ValidationMode::Strict)
            .expect_err("unknown component must fail in strict mode");
        assert_eq!(err.code, "UNKNOWN_COMPONENT");
        assert!(
            err.did_you_mean.iter().any(|s| s == "point_light"),
            "expected 'point_light' suggestion, got {:?}",
            err.did_you_mean
        );
        assert_eq!(world.entity_count(), before, "failed strict spawn must not create entity");
    }

    #[test]
    fn strict_spawn_rejects_unknown_inner_field_but_allows_open_maps() {
        let mut world = GameWorld::default();

        // Unknown inner field on PointLightComp must be caught with suggestion
        let mut bad_bp = EntityBlueprint {
            name: "BadFieldLamp".into(),
            ..Default::default()
        };
        bad_bp.components.insert(
            "point_light".into(),
            json!({ "intnsity": 3.0 }),
        );
        let err = world
            .try_spawn_blueprint(bad_bp, ValidationMode::Strict)
            .expect_err("typo inner field must fail");
        assert_eq!(err.code, "UNKNOWN_FIELD");
        assert!(
            err.did_you_mean.iter().any(|s| s == "intensity"),
            "expected 'intensity' suggestion, got {:?}",
            err.did_you_mean
        );

        // Open maps (CustomDataComp.values & ScriptComp.params) must pass cleanly
        let mut cd = CustomDataComp::default();
        cd.values.insert("arbitrary_user_key".into(), json!({ "nested": 42 }));
        let mut sc = ScriptComp::default();
        sc.script_path = "gameplay/hero".into();
        sc.params.insert("custom_hp".into(), ScriptValue::Number(100.0));
        let ok_bp = EntityBlueprint {
            name: "DynamicMapEntity".into(),
            ..Default::default()
        }
        .with_comp("custom_data", &cd)
        .with_comp("script", &sc);
        let id = world
            .try_spawn_blueprint(ok_bp, ValidationMode::Strict)
            .expect("open map components must pass strict validation");
        assert!(world.get_comp::<CustomDataComp>(id).is_some());
        assert!(world.get_comp::<ScriptComp>(id).is_some());
    }

    #[test]
    fn merge_patch_preserves_untouched_component_fields_and_atomic_on_error() {
        let mut world = GameWorld::default();
        let light = PointLightComp {
            color: [1.0, 0.5, 0.2],
            intensity: 4.5,
            radius: 12.0,
            ..Default::default()
        };
        let id = world
            .try_spawn_blueprint(
                EntityBlueprint {
                    name: "Torch".into(),
                    ..Default::default()
                }
                .with_comp("point_light", &light),
                ValidationMode::Strict,
            )
            .unwrap();

        // Merge patch changes ONLY intensity while keeping custom color_srgb and radius intact
        let mut patch = EntityPatch {
            merge_components: true,
            ..Default::default()
        };
        patch.components.insert("point_light".into(), Some(json!({ "intensity": 9.0 })));
        world
            .try_patch_entity_with_mode(id, patch, ValidationMode::Strict)
            .expect("merge patch should succeed");

        let after = world.get_comp::<PointLightComp>(id).unwrap();
        assert!((after.intensity - 9.0).abs() < 1e-5);
        assert!((after.radius - 12.0).abs() < 1e-5);
        assert!((after.color[1] - 0.5).abs() < 1e-5);
        drop(after);

        // Failed patch (name change + typo field) must leave name completely untouched (atomic)
        let mut bad_patch = EntityPatch {
            name: Some("ShouldNotApply".into()),
            merge_components: true,
            ..Default::default()
        };
        bad_patch.components.insert("point_light".into(), Some(json!({ "raduis": 20.0 })));
        let err = world
            .try_patch_entity_with_mode(id, bad_patch, ValidationMode::Strict)
            .expect_err("bad field should fail");
        assert_eq!(err.code, "UNKNOWN_FIELD");
        assert_eq!(world.export_blueprint(id).unwrap().name, "Torch");
    }

    #[test]
    fn strict_mode_rejects_nan_or_zero_scale_transform() {
        let mut world = GameWorld::default();
        let bp = EntityBlueprint {
            name: "BadTransform".into(),
            transform: Transform {
                pos: [f32::NAN, 0.0, 0.0],
                rot_deg: [0.0; 3],
                scale: [1.0; 3],
            },
            ..Default::default()
        };
        let err = world
            .try_spawn_blueprint(bp, ValidationMode::Strict)
            .expect_err("NaN transform must fail");
        assert_eq!(err.code, "INVALID_TRANSFORM");
    }

    #[test]
    fn diagnostic_tagged_string_roundtrips() {
        let diag = AgentDiagnostic::unknown_component("blueprint.components.foo", "foo", &["bar", "food"]);
        let tagged = diag.to_tagged_string();
        let parsed = AgentDiagnostic::parse_tagged_str(&tagged).expect("roundtrip");
        assert_eq!(parsed, diag);
    }
}
