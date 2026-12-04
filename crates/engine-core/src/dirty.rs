use bitflags::bitflags;
use std::collections::HashSet;

bitflags! {
    /// Unified reconciliation flags emitted by CommandBus / ECS edits so UI, CLI, and IPC
    /// all trigger deterministic GPU/SDF updates through one single sync step.
    #[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
    pub struct DirtyFlags: u32 {
        const NONE            = 0;
        const REBAKE_SDF      = 1 << 0;
        const UPLOAD_WORLD    = 1 << 1;
        const UPDATE_PALETTE  = 1 << 2;
        const VIRTUAL_SIZE    = 1 << 3;
        const REBUILD_MPM     = 1 << 4;
        const FRAME_CAMERA    = 1 << 5;
        const TRANSFORMS      = 1 << 6;
        const SYNC_INSTANCES  = 1 << 7;
        const MATERIALS       = 1 << 8;
        const VOLUMES         = 1 << 9;
    }
}

/// Fine-grained per-entity dirty set emitted by `CommandBus` and consumed by `EngineSchedule`.
#[derive(Clone, Debug, Default)]
pub struct DirtySet {
    pub flags: DirtyFlags,
    /// Entity IDs whose Transform, Active, Parent, or GPU Material changed (O(1) GPU sync).
    pub dirty_instances: HashSet<u64>,
    /// Entity IDs whose MaterialGpu slot changed (O(1) 64B GPU material write, zero CPU re-bake).
    pub dirty_materials: HashSet<u64>,
    /// Entity IDs whose procedural geometry, asset reference, CSG children, or physics changed.
    pub dirty_assets: HashSet<u64>,
    /// True when full scene asset/instance topology must be re-assembled (Load / Spawn / Delete / Undo / Rebake).
    pub full_asset_rebuild: bool,
    /// True when MPM physics buffers must be rebuilt.
    pub physics_dirty: bool,
}

impl DirtySet {
    pub fn from_flags(flags: DirtyFlags) -> Self {
        let full_asset_rebuild =
            flags.intersects(DirtyFlags::REBAKE_SDF | DirtyFlags::UPLOAD_WORLD);
        let physics_dirty =
            flags.intersects(DirtyFlags::REBAKE_SDF | DirtyFlags::REBUILD_MPM);
        Self {
            flags,
            dirty_instances: HashSet::new(),
            dirty_materials: HashSet::new(),
            dirty_assets: HashSet::new(),
            full_asset_rebuild,
            physics_dirty,
        }
    }

    pub fn mark_instance(&mut self, entity_id: u64) {
        self.flags |= DirtyFlags::SYNC_INSTANCES | DirtyFlags::TRANSFORMS;
        self.dirty_instances.insert(entity_id);
    }

    pub fn mark_material(&mut self, entity_id: u64) {
        self.flags |= DirtyFlags::MATERIALS | DirtyFlags::SYNC_INSTANCES;
        self.dirty_materials.insert(entity_id);
    }

    pub fn mark_asset(&mut self, entity_id: u64) {
        self.flags |= DirtyFlags::REBAKE_SDF | DirtyFlags::UPLOAD_WORLD | DirtyFlags::REBUILD_MPM;
        self.dirty_assets.insert(entity_id);
        self.full_asset_rebuild = true;
        self.physics_dirty = true;
    }

    pub fn mark_full_rebuild(&mut self) {
        self.flags |= DirtyFlags::REBAKE_SDF | DirtyFlags::UPLOAD_WORLD | DirtyFlags::REBUILD_MPM;
        self.full_asset_rebuild = true;
        self.physics_dirty = true;
    }

    pub fn merge(&mut self, other: &DirtySet) {
        self.flags |= other.flags;
        self.dirty_instances.extend(&other.dirty_instances);
        self.dirty_materials.extend(&other.dirty_materials);
        self.dirty_assets.extend(&other.dirty_assets);
        self.full_asset_rebuild |= other.full_asset_rebuild;
        self.physics_dirty |= other.physics_dirty;
    }

    pub fn needs_asset_sync(&self) -> bool {
        self.full_asset_rebuild
            || !self.dirty_assets.is_empty()
            || self
                .flags
                .intersects(DirtyFlags::REBAKE_SDF | DirtyFlags::UPLOAD_WORLD | DirtyFlags::REBUILD_MPM)
    }

    pub fn needs_instance_sync(&self) -> bool {
        !self.dirty_instances.is_empty()
            || !self.dirty_materials.is_empty()
            || self
                .flags
                .intersects(DirtyFlags::SYNC_INSTANCES | DirtyFlags::MATERIALS)
    }

    pub fn needs_material_sync(&self) -> bool {
        !self.dirty_materials.is_empty() || self.flags.contains(DirtyFlags::MATERIALS)
    }

    pub fn is_empty(&self) -> bool {
        self.flags.is_empty()
            && self.dirty_instances.is_empty()
            && self.dirty_materials.is_empty()
            && self.dirty_assets.is_empty()
            && !self.full_asset_rebuild
            && !self.physics_dirty
    }

    pub fn clear(&mut self) {
        self.flags = DirtyFlags::NONE;
        self.dirty_instances.clear();
        self.dirty_materials.clear();
        self.dirty_assets.clear();
        self.full_asset_rebuild = false;
        self.physics_dirty = false;
    }
}
