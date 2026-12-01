use std::any::{Any, TypeId};
use std::collections::HashMap;

/// Per-frame type-indexed blackboard for sharing virtual handles and resolution metadata
/// across decoupled RenderGraph feature passes (modeled after UE 5.9 `FRDGBlackboard`).
#[derive(Default)]
pub struct RgBlackboard {
    entries: HashMap<TypeId, Box<dyn Any>>,
}

impl RgBlackboard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert<T: 'static>(&mut self, value: T) -> Option<T> {
        self.entries
            .insert(TypeId::of::<T>(), Box::new(value))
            .and_then(|old| old.downcast::<T>().ok().map(|b| *b))
    }

    pub fn get<T: 'static>(&self) -> Option<&T> {
        self.entries
            .get(&TypeId::of::<T>())
            .and_then(|v| v.downcast_ref::<T>())
    }

    pub fn get_mut<T: 'static>(&mut self) -> Option<&mut T> {
        self.entries
            .get_mut(&TypeId::of::<T>())
            .and_then(|v| v.downcast_mut::<T>())
    }

    pub fn expect<T: 'static>(&self) -> &T {
        self.get::<T>().unwrap_or_else(|| {
            panic!(
                "RgBlackboard missing required entry of type {}",
                std::any::type_name::<T>()
            )
        })
    }

    pub fn contains<T: 'static>(&self) -> bool {
        self.entries.contains_key(&TypeId::of::<T>())
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Multi-resolution domain descriptor shared via `RgBlackboard`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FrameResolutionConfig {
    pub shadow_res: u32,
    pub virtual_w: u32,
    pub virtual_h: u32,
    pub output_w: u32,
    pub output_h: u32,
    pub pixel_scale: u32,
}
