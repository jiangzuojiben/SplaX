use crate::voxel::VoxelMaterialKind;
use engine_core::render_settings::FootprintShape;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// 8-bit voxel material slot index (`0` = Empty, `1..=7` = built-in defaults, `8..=255` = custom slots;
/// all `1..=255` slots can be customized or overridden in a `VoxelPalette`).
pub type VoxelMaterialId = u8;

/// Reserved empty voxel slot.
pub const EMPTY_MATERIAL_ID: VoxelMaterialId = 0;

/// First non-built-in custom slot index.
pub const FIRST_CUSTOM_SLOT: VoxelMaterialId = 8;

/// Default secondary explosion power for custom explosive materials.
pub const DEFAULT_EXPLOSIVE_POWER: f32 = 5.2;

/// Default subtle per-voxel RGB jitter ratio used by the splat baker.
pub const DEFAULT_COLOR_JITTER: f32 = 0.06;

fn default_name() -> String {
    "Custom".to_string()
}

fn default_base_kind() -> VoxelMaterialKind {
    VoxelMaterialKind::Stone
}

fn default_color() -> [u8; 3] {
    [140, 144, 152]
}

fn default_inner_color() -> [u8; 3] {
    [104, 108, 116]
}

fn default_ramp_id() -> u8 {
    1
}

fn default_footprint() -> FootprintShape {
    FootprintShape::Chip
}

fn default_splat_density() -> f32 {
    0.98
}

fn default_hardness() -> f32 {
    2.4
}

fn default_density() -> f32 {
    2.5
}

fn default_explosive_power() -> f32 {
    DEFAULT_EXPLOSIVE_POWER
}

fn default_color_jitter() -> f32 {
    DEFAULT_COLOR_JITTER
}

/// Derive a visually distinct interior fracture color from an outer RGB color.
#[inline]
pub fn derive_inner_color(rgb: [u8; 3]) -> [u8; 3] {
    let luma = 0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32;
    if luma < 56.0 {
        // Very dark outer material -> slightly lighter fractured interior for readability.
        [
            (rgb[0] as f32 * 1.25 + 22.0).clamp(0.0, 255.0).round() as u8,
            (rgb[1] as f32 * 1.25 + 22.0).clamp(0.0, 255.0).round() as u8,
            (rgb[2] as f32 * 1.25 + 22.0).clamp(0.0, 255.0).round() as u8,
        ]
    } else {
        // Standard material -> ~24% darker fractured interior.
        [
            (rgb[0] as f32 * 0.76).clamp(0.0, 255.0).round() as u8,
            (rgb[1] as f32 * 0.76).clamp(0.0, 255.0).round() as u8,
            (rgb[2] as f32 * 0.76).clamp(0.0, 255.0).round() as u8,
        ]
    }
}

/// Full visual, physical, and chemical definition for a voxel palette slot (`1..=255`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct VoxelMaterialDef {
    #[serde(default = "default_name")]
    pub name: String,
    #[serde(default = "default_base_kind")]
    pub base_kind: VoxelMaterialKind,
    #[serde(default = "default_color")]
    pub color: [u8; 3],
    #[serde(default = "default_inner_color")]
    pub inner_color: [u8; 3],
    #[serde(default = "default_ramp_id")]
    pub ramp_id: u8,
    #[serde(default = "default_footprint")]
    pub footprint: FootprintShape,
    #[serde(default = "default_splat_density")]
    pub splat_density: f32,
    #[serde(default = "default_hardness")]
    pub hardness: f32,
    #[serde(default = "default_density")]
    pub density: f32,
    pub flammability: f32,
    pub conductivity: f32,
    pub meltable: bool,
    pub explosive_radius: f32,
    #[serde(default = "default_explosive_power")]
    pub explosive_power: f32,
    #[serde(default = "default_color_jitter")]
    pub color_jitter: f32,
}

impl Default for VoxelMaterialDef {
    fn default() -> Self {
        Self::from_kind(VoxelMaterialKind::Stone)
    }
}

impl VoxelMaterialDef {
    /// Build a `VoxelMaterialDef` directly from one of the built-in `VoxelMaterialKind`s.
    pub fn from_kind(kind: VoxelMaterialKind) -> Self {
        let p = kind.props();
        let splat_density = match kind {
            VoxelMaterialKind::Empty => 0.0,
            VoxelMaterialKind::Glass => 0.82,
            _ => 0.98,
        };
        Self {
            name: p.name.into_owned(),
            base_kind: kind,
            color: p.color,
            inner_color: p.inner_color,
            ramp_id: p.ramp_id,
            footprint: p.footprint,
            splat_density,
            hardness: p.hardness,
            density: p.density,
            flammability: p.flammability,
            conductivity: p.conductivity,
            meltable: kind == VoxelMaterialKind::Ice,
            explosive_radius: p.explosive_radius,
            explosive_power: DEFAULT_EXPLOSIVE_POWER,
            color_jitter: DEFAULT_COLOR_JITTER,
        }
    }

    /// Build a custom-colored material inheriting physical defaults from `base_kind`.
    pub fn from_rgb_and_kind(
        name: impl Into<String>,
        color: [u8; 3],
        base_kind: VoxelMaterialKind,
    ) -> Self {
        let safe_kind = if base_kind.is_solid() {
            base_kind
        } else {
            VoxelMaterialKind::Stone
        };
        let mut def = Self::from_kind(safe_kind);
        def.name = name.into();
        def.color = color;
        def.inner_color = derive_inner_color(color);
        def
    }

    /// Return a finite, range-sanitized copy safe for physics, fracture, and splat baking.
    pub fn sanitized(&self) -> Self {
        let clamp_f = |v: f32, lo: f32, hi: f32, fb: f32| -> f32 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fb
            }
        };
        let base_kind = if self.base_kind.is_solid() {
            self.base_kind
        } else {
            VoxelMaterialKind::Stone
        };
        let name = if self.name.trim().is_empty() {
            format!("{base_kind:?}")
        } else {
            self.name.trim().chars().take(64).collect()
        };
        Self {
            name,
            base_kind,
            color: self.color,
            inner_color: self.inner_color,
            ramp_id: self.ramp_id.min(7),
            footprint: self.footprint,
            splat_density: clamp_f(self.splat_density, 0.05, 1.0, 0.98),
            hardness: clamp_f(self.hardness, 0.05, 100.0, 2.4),
            density: clamp_f(self.density, 0.05, 50.0, 2.5),
            flammability: clamp_f(self.flammability, 0.0, 1.0, 0.0),
            conductivity: clamp_f(self.conductivity, 0.0, 1.0, 0.0),
            meltable: self.meltable,
            explosive_radius: clamp_f(self.explosive_radius, 0.0, 24.0, 0.0),
            explosive_power: clamp_f(self.explosive_power, 0.1, 100.0, DEFAULT_EXPLOSIVE_POWER),
            color_jitter: clamp_f(self.color_jitter, 0.0, 0.25, DEFAULT_COLOR_JITTER),
        }
    }

    #[inline]
    pub fn is_flammable(&self) -> bool {
        self.flammability > 0.3
    }

    #[inline]
    pub fn is_explosive(&self) -> bool {
        self.explosive_radius > 0.0
    }

    #[inline]
    pub fn is_conductive(&self) -> bool {
        self.conductivity >= 0.5
    }

    /// Deterministic 64-bit hash of visual & physical properties affecting baking or simulation.
    pub fn content_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        #[inline]
        fn mix_bytes(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        #[inline]
        fn mix_f32(h: &mut u64, v: f32) {
            let bits = if v.is_finite() { v.to_bits() } else { 0 };
            mix_bytes(h, &bits.to_le_bytes());
        }
        mix_bytes(&mut h, self.name.as_bytes());
        mix_bytes(&mut h, &[self.base_kind as u8]);
        mix_bytes(&mut h, &self.color);
        mix_bytes(&mut h, &self.inner_color);
        mix_bytes(&mut h, &[self.ramp_id, self.footprint as u8, u8::from(self.meltable)]);
        mix_f32(&mut h, self.splat_density);
        mix_f32(&mut h, self.hardness);
        mix_f32(&mut h, self.density);
        mix_f32(&mut h, self.flammability);
        mix_f32(&mut h, self.conductivity);
        mix_f32(&mut h, self.explosive_radius);
        mix_f32(&mut h, self.explosive_power);
        mix_f32(&mut h, self.color_jitter);
        h
    }
}

/// Sparse palette mapping voxel slot IDs (`1..=255`) to custom `VoxelMaterialDef`s.
///
/// Any slot not explicitly present falls back to the built-in `VoxelMaterialKind` for `1..=7`
/// or `Stone` for `8..=255`. Keeping `entries` empty incurs zero serialization overhead for
/// built-in procedural recipes and ensures 100% backward compatibility with existing scenes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct VoxelPalette {
    pub entries: BTreeMap<u8, VoxelMaterialDef>,
}

impl VoxelPalette {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn get(&self, id: VoxelMaterialId) -> Option<&VoxelMaterialDef> {
        if id == EMPTY_MATERIAL_ID {
            None
        } else {
            self.entries.get(&id)
        }
    }

    /// Insert or override a palette slot (`1..=255`). Slot `0` (Empty) is ignored.
    pub fn set(&mut self, id: VoxelMaterialId, def: VoxelMaterialDef) {
        if id == EMPTY_MATERIAL_ID {
            return;
        }
        self.entries.insert(id, def.sanitized());
    }

    pub fn remove(&mut self, id: VoxelMaterialId) -> Option<VoxelMaterialDef> {
        self.entries.remove(&id)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Resolve a slot ID (`0..=255`) into its effective `VoxelMaterialDef`.
    pub fn resolve(&self, id: VoxelMaterialId) -> VoxelMaterialDef {
        if id == EMPTY_MATERIAL_ID {
            return VoxelMaterialDef::from_kind(VoxelMaterialKind::Empty);
        }
        if let Some(def) = self.entries.get(&id) {
            return def.sanitized();
        }
        let built_in = VoxelMaterialKind::from_u8(id);
        if built_in.is_solid() {
            VoxelMaterialDef::from_kind(built_in)
        } else {
            VoxelMaterialDef::from_kind(VoxelMaterialKind::Stone)
        }
    }

    /// Allocation-free lookup of a slot's underlying `VoxelMaterialKind` (used on hot paths).
    #[inline]
    pub fn base_kind(&self, id: VoxelMaterialId) -> VoxelMaterialKind {
        if id == EMPTY_MATERIAL_ID {
            return VoxelMaterialKind::Empty;
        }
        if let Some(def) = self.entries.get(&id) {
            return if def.base_kind.is_solid() {
                def.base_kind
            } else {
                VoxelMaterialKind::Stone
            };
        }
        let built_in = VoxelMaterialKind::from_u8(id);
        if built_in.is_solid() {
            built_in
        } else {
            VoxelMaterialKind::Stone
        }
    }

    /// Allocation-free check for whether a slot is flammable (`flammability > 0.3`).
    #[inline]
    pub fn is_slot_flammable(&self, id: VoxelMaterialId) -> bool {
        if id == EMPTY_MATERIAL_ID {
            return false;
        }
        if let Some(def) = self.entries.get(&id) {
            return def.flammability.is_finite() && def.flammability > 0.3;
        }
        let built_in = VoxelMaterialKind::from_u8(id);
        built_in.is_solid() && built_in.props().flammability > 0.3
    }

    /// Allocation-free check for whether a slot triggers explosions (`explosive_radius > 0.0`).
    #[inline]
    pub fn is_slot_explosive(&self, id: VoxelMaterialId) -> bool {
        if id == EMPTY_MATERIAL_ID {
            return false;
        }
        if let Some(def) = self.entries.get(&id) {
            return def.explosive_radius.is_finite() && def.explosive_radius > 0.0;
        }
        VoxelMaterialKind::from_u8(id) == VoxelMaterialKind::Explosive
    }

    /// Allocation-free check for whether a slot is meltable by heat.
    #[inline]
    pub fn is_slot_meltable(&self, id: VoxelMaterialId) -> bool {
        if id == EMPTY_MATERIAL_ID {
            return false;
        }
        if let Some(def) = self.entries.get(&id) {
            return def.meltable;
        }
        VoxelMaterialKind::from_u8(id) == VoxelMaterialKind::Ice
    }

    /// Allocation-free check for whether a slot is electrically conductive (`conductivity >= 0.5`).
    #[inline]
    pub fn is_slot_conductive(&self, id: VoxelMaterialId) -> bool {
        if id == EMPTY_MATERIAL_ID {
            return false;
        }
        if let Some(def) = self.entries.get(&id) {
            return def.conductivity.is_finite() && def.conductivity >= 0.5;
        }
        VoxelMaterialKind::from_u8(id) == VoxelMaterialKind::Metal
    }

    /// Allocate the first unused custom slot in `8..=255`, or `None` if all custom slots are occupied.
    pub fn allocate_slot(&mut self, def: VoxelMaterialDef) -> Option<VoxelMaterialId> {
        for slot in FIRST_CUSTOM_SLOT..=u8::MAX {
            if !self.entries.contains_key(&slot) {
                self.entries.insert(slot, def.sanitized());
                return Some(slot);
            }
        }
        None
    }

    /// Merge `self` (base palette) with `overrides` (entity-level overrides take precedence).
    pub fn merged_with_override(&self, overrides: &VoxelPalette) -> VoxelPalette {
        if overrides.is_empty() {
            return self.clone();
        }
        if self.is_empty() {
            return overrides.clone();
        }
        let mut merged = self.clone();
        for (&slot, def) in &overrides.entries {
            if slot != EMPTY_MATERIAL_ID {
                merged.entries.insert(slot, def.sanitized());
            }
        }
        merged
    }

    /// Retain only custom entries referenced in `used` (keeps detached debris fragments compact).
    pub fn compact_for_used_ids(&self, used: &[bool; 256]) -> VoxelPalette {
        if self.entries.is_empty() {
            return VoxelPalette::default();
        }
        let mut out = BTreeMap::new();
        for (&slot, def) in &self.entries {
            if slot != EMPTY_MATERIAL_ID && used[slot as usize] {
                out.insert(slot, def.clone());
            }
        }
        VoxelPalette { entries: out }
    }

    /// Deterministic hash of a single slot's resolved appearance & material definition.
    #[inline]
    pub fn slot_hash(&self, id: VoxelMaterialId) -> u64 {
        if id == EMPTY_MATERIAL_ID {
            return 0;
        }
        if let Some(def) = self.entries.get(&id) {
            def.content_hash() ^ ((id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        } else {
            (id as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        }
    }

    /// Deterministic 64-bit hash of the entire palette.
    pub fn content_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for (&slot, def) in &self.entries {
            h ^= slot as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            h ^= def.content_hash();
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }
}
