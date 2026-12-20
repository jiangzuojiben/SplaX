//! Open-ended `ContactKind` with built-in physical contact categories and project-defined custom tags.

use schemars::{JsonSchema, r#gen::SchemaGenerator, schema::Schema};
use serde::de::{self, EnumAccess, VariantAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

/// Physical contact category used to match rules in a `ContactMatrixAsset`.
/// Built-in variants cover common engine events; `Custom(String)` allows games to add
/// arbitrary normalized snake_case kinds (e.g. `"snow_dive"`, `"skid"`, `"swim_enter"`)
/// without modifying engine code.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ContactKind {
    Footstep,
    Land,
    #[default]
    Impact,
    Scrape,
    Slash,
    ProjectileHit,
    Fracture,
    ChemReaction,
    Custom(String),
}

impl ContactKind {
    /// Parse a contact kind string (case-insensitive, supports all legacy aliases).
    /// Returns `None` only for empty/whitespace-only inputs.
    pub fn parse(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return None;
        }
        let lower = trimmed.to_ascii_lowercase();
        Some(match lower.as_str() {
            "footstep" | "step" => Self::Footstep,
            "land" | "landing" => Self::Land,
            "impact" | "hit" => Self::Impact,
            "scrape" | "slide" => Self::Scrape,
            "slash" | "cut" => Self::Slash,
            "projectile_hit" | "projectilehit" | "projectile" => Self::ProjectileHit,
            "fracture" | "break" | "blast" => Self::Fracture,
            "chem_reaction" | "chemreaction" | "chem" => Self::ChemReaction,
            _ => Self::Custom(lower),
        })
    }

    /// Canonical lowercase snake_case name.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Footstep => "footstep",
            Self::Land => "land",
            Self::Impact => "impact",
            Self::Scrape => "scrape",
            Self::Slash => "slash",
            Self::ProjectileHit => "projectile_hit",
            Self::Fracture => "fracture",
            Self::ChemReaction => "chem_reaction",
            Self::Custom(s) => s.as_str(),
        }
    }
}

impl fmt::Display for ContactKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for ContactKind {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::Footstep => serializer.serialize_unit_variant("ContactKind", 0, "footstep"),
            Self::Land => serializer.serialize_unit_variant("ContactKind", 1, "land"),
            Self::Impact => serializer.serialize_unit_variant("ContactKind", 2, "impact"),
            Self::Scrape => serializer.serialize_unit_variant("ContactKind", 3, "scrape"),
            Self::Slash => serializer.serialize_unit_variant("ContactKind", 4, "slash"),
            Self::ProjectileHit => {
                serializer.serialize_unit_variant("ContactKind", 5, "projectile_hit")
            }
            Self::Fracture => serializer.serialize_unit_variant("ContactKind", 6, "fracture"),
            Self::ChemReaction => {
                serializer.serialize_unit_variant("ContactKind", 7, "chem_reaction")
            }
            Self::Custom(s) => serializer.serialize_newtype_variant("ContactKind", 8, "custom", s),
        }
    }
}

const CONTACT_KIND_VARIANTS: &[&str] = &[
    "footstep",
    "land",
    "impact",
    "scrape",
    "slash",
    "projectile_hit",
    "fracture",
    "chem_reaction",
    "custom",
];

struct ContactKindVariantVisitor;

impl<'de> Visitor<'de> for ContactKindVariantVisitor {
    type Value = String;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a contact kind name or custom contact kind string")
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(v.to_string())
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(v)
    }
}

struct ContactKindVariantSeed;

impl<'de> de::DeserializeSeed<'de> for ContactKindVariantSeed {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_identifier(ContactKindVariantVisitor)
    }
}

struct ContactKindVisitor;

impl<'de> Visitor<'de> for ContactKindVisitor {
    type Value = ContactKind;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a contact kind string or legacy enum variant")
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        ContactKind::parse(v).ok_or_else(|| E::custom("contact kind cannot be empty"))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.visit_str(&v)
    }

    fn visit_enum<A>(self, data: A) -> Result<Self::Value, A::Error>
    where
        A: EnumAccess<'de>,
    {
        let (variant_name, variant_access) = data.variant_seed(ContactKindVariantSeed)?;
        if variant_name.eq_ignore_ascii_case("custom") {
            let custom_val: String = variant_access.newtype_variant()?;
            ContactKind::parse(&custom_val)
                .ok_or_else(|| de::Error::custom("custom contact kind cannot be empty"))
        } else {
            variant_access.unit_variant()?;
            ContactKind::parse(&variant_name)
                .ok_or_else(|| de::Error::custom("contact kind cannot be empty"))
        }
    }
}

impl<'de> Deserialize<'de> for ContactKind {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        // Supports:
        // - Legacy RON unit identifiers (`slash`, `Footstep`, `projectile_hit`)
        // - Custom RON identifiers (`snow_dive`) & newtype (`custom("snow_dive")`)
        // - JSON strings (`"slash"`, `"snow_dive"`) & externally tagged (`{"custom":"snow_dive"}`)
        deserializer.deserialize_enum("ContactKind", CONTACT_KIND_VARIANTS, ContactKindVisitor)
    }
}

impl JsonSchema for ContactKind {
    fn schema_name() -> String {
        "ContactKind".to_string()
    }

    fn json_schema(generator: &mut SchemaGenerator) -> Schema {
        let mut schema = <String as JsonSchema>::json_schema(generator);
        if let Schema::Object(ref mut obj) = schema {
            let meta = obj.metadata();
            meta.description = Some(
                "Physical contact kind: built-in ('footstep', 'land', 'impact', 'scrape', 'slash', 'projectile_hit', 'fracture', 'chem_reaction') or any custom lowercase snake_case tag."
                    .to_string(),
            );
        }
        schema
    }
}
