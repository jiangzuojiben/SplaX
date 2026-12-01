use bitflags::bitflags;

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
    }
}
