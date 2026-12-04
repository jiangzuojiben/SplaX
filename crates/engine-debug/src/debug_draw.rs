//! Immediate & timed-TTL 3D Debug Draw primitive queue (rendered inside Studio viewport per 2B).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub const MAX_DEBUG_PRIMITIVES: usize = 4096;

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum DebugDrawCategory {
    #[default]
    User,
    Gameplay,
    Nav,
    Trigger,
    Physics,
    Audio,
    Volume,
    Camera,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DebugPrimitive {
    Line {
        start: [f32; 3],
        end: [f32; 3],
    },
    Ray {
        origin: [f32; 3],
        dir: [f32; 3],
        length: f32,
    },
    Arrow {
        start: [f32; 3],
        end: [f32; 3],
        #[serde(default = "default_head")]
        head_size: f32,
    },
    Box {
        center: [f32; 3],
        half_extents: [f32; 3],
    },
    Sphere {
        center: [f32; 3],
        radius: f32,
        #[serde(default = "default_segments")]
        segments: u8,
    },
    Capsule {
        center: [f32; 3],
        radius: f32,
        half_height: f32,
    },
    Axes {
        origin: [f32; 3],
        #[serde(default = "default_axes")]
        size: f32,
    },
    WorldText {
        pos: [f32; 3],
        text: String,
    },
}

fn default_head() -> f32 {
    0.18
}
fn default_segments() -> u8 {
    20
}
fn default_axes() -> f32 {
    0.5
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DebugDrawItem {
    pub primitive: DebugPrimitive,
    pub color: [u8; 4],
    pub category: DebugDrawCategory,
    /// Remaining lifetime in seconds (`<= 0.0` means draw for 1 frame and clear on next tick).
    pub remaining_sec: f32,
    pub thickness: f32,
}

#[inline]
fn clean3(v: [f32; 3]) -> [f32; 3] {
    [
        if v[0].is_finite() { v[0] } else { 0.0 },
        if v[1].is_finite() { v[1] } else { 0.0 },
        if v[2].is_finite() { v[2] } else { 0.0 },
    ]
}

#[inline]
fn clean_pos(v: f32, fallback: f32) -> f32 {
    if v.is_finite() && v > 0.0 { v } else { fallback }
}

/// Thread-local / host-owned 3D Debug Draw queue with TTL expiration and category filtering.
#[derive(Clone, Debug)]
pub struct DebugDrawQueue {
    pub enabled: bool,
    pub disabled_categories: HashSet<DebugDrawCategory>,
    items: Vec<DebugDrawItem>,
}

impl Default for DebugDrawQueue {
    fn default() -> Self {
        Self {
            enabled: true,
            disabled_categories: HashSet::new(),
            items: Vec::new(),
        }
    }
}

impl DebugDrawQueue {
    pub fn push(
        &mut self,
        primitive: DebugPrimitive,
        color: [u8; 4],
        category: DebugDrawCategory,
        duration_sec: f32,
        thickness: f32,
    ) {
        if self.items.len() >= MAX_DEBUG_PRIMITIVES {
            self.items.remove(0);
        }
        let sanitized = match primitive {
            DebugPrimitive::Line { start, end } => DebugPrimitive::Line {
                start: clean3(start),
                end: clean3(end),
            },
            DebugPrimitive::Ray {
                origin,
                dir,
                length,
            } => DebugPrimitive::Ray {
                origin: clean3(origin),
                dir: clean3(dir),
                length: clean_pos(length, 1.0).min(1000.0),
            },
            DebugPrimitive::Arrow {
                start,
                end,
                head_size,
            } => DebugPrimitive::Arrow {
                start: clean3(start),
                end: clean3(end),
                head_size: clean_pos(head_size, 0.18).min(5.0),
            },
            DebugPrimitive::Box {
                center,
                half_extents,
            } => {
                let h = clean3(half_extents);
                DebugPrimitive::Box {
                    center: clean3(center),
                    half_extents: [h[0].abs(), h[1].abs(), h[2].abs()],
                }
            }
            DebugPrimitive::Sphere {
                center,
                radius,
                segments,
            } => DebugPrimitive::Sphere {
                center: clean3(center),
                radius: clean_pos(radius, 0.25).min(500.0),
                segments: segments.clamp(8, 48),
            },
            DebugPrimitive::Capsule {
                center,
                radius,
                half_height,
            } => DebugPrimitive::Capsule {
                center: clean3(center),
                radius: clean_pos(radius, 0.25).min(100.0),
                half_height: clean_pos(half_height, 0.5).min(200.0),
            },
            DebugPrimitive::Axes { origin, size } => DebugPrimitive::Axes {
                origin: clean3(origin),
                size: clean_pos(size, 0.5).min(50.0),
            },
            DebugPrimitive::WorldText { pos, text } => DebugPrimitive::WorldText {
                pos: clean3(pos),
                text,
            },
        };
        let dur = if duration_sec.is_finite() {
            duration_sec.clamp(0.0, 300.0)
        } else {
            0.0
        };
        self.items.push(DebugDrawItem {
            primitive: sanitized,
            color,
            category,
            remaining_sec: dur,
            thickness: clean_pos(thickness, 1.5).clamp(0.5, 8.0),
        });
    }

    pub fn line(&mut self, start: [f32; 3], end: [f32; 3], color: [u8; 4], duration_sec: f32) {
        self.push(
            DebugPrimitive::Line { start, end },
            color,
            DebugDrawCategory::User,
            duration_sec,
            1.5,
        );
    }

    pub fn ray(&mut self, origin: [f32; 3], dir: [f32; 3], length: f32, color: [u8; 4], duration_sec: f32) {
        self.push(
            DebugPrimitive::Ray { origin, dir, length },
            color,
            DebugDrawCategory::User,
            duration_sec,
            1.5,
        );
    }

    pub fn arrow(&mut self, start: [f32; 3], end: [f32; 3], color: [u8; 4], duration_sec: f32) {
        self.push(
            DebugPrimitive::Arrow {
                start,
                end,
                head_size: 0.18,
            },
            color,
            DebugDrawCategory::User,
            duration_sec,
            1.8,
        );
    }

    pub fn box_wire(&mut self, center: [f32; 3], half_extents: [f32; 3], color: [u8; 4], duration_sec: f32) {
        self.push(
            DebugPrimitive::Box {
                center,
                half_extents,
            },
            color,
            DebugDrawCategory::User,
            duration_sec,
            1.5,
        );
    }

    pub fn sphere(&mut self, center: [f32; 3], radius: f32, color: [u8; 4], duration_sec: f32) {
        self.push(
            DebugPrimitive::Sphere {
                center,
                radius,
                segments: 20,
            },
            color,
            DebugDrawCategory::User,
            duration_sec,
            1.5,
        );
    }

    pub fn capsule(&mut self, center: [f32; 3], radius: f32, half_height: f32, color: [u8; 4], duration_sec: f32) {
        self.push(
            DebugPrimitive::Capsule {
                center,
                radius,
                half_height,
            },
            color,
            DebugDrawCategory::User,
            duration_sec,
            1.5,
        );
    }

    pub fn axes(&mut self, origin: [f32; 3], size: f32, duration_sec: f32) {
        self.push(
            DebugPrimitive::Axes { origin, size },
            [255, 255, 255, 255],
            DebugDrawCategory::User,
            duration_sec,
            1.8,
        );
    }

    pub fn world_text(&mut self, pos: [f32; 3], text: impl Into<String>, color: [u8; 4], duration_sec: f32) {
        self.push(
            DebugPrimitive::WorldText {
                pos,
                text: text.into(),
            },
            color,
            DebugDrawCategory::User,
            duration_sec,
            1.0,
        );
    }

    /// Advance lifetimes by `dt` seconds and prune expired items.
    pub fn tick(&mut self, dt: f32) {
        let dt = if dt.is_finite() && dt >= 0.0 { dt } else { 0.0 };
        self.items.retain_mut(|item| {
            if item.remaining_sec <= 0.0 {
                false
            } else {
                item.remaining_sec -= dt;
                item.remaining_sec > 0.0
            }
        });
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn visible_items(&self) -> impl Iterator<Item = &DebugDrawItem> {
        let enabled = self.enabled;
        let disabled = &self.disabled_categories;
        self.items
            .iter()
            .filter(move |it| enabled && !disabled.contains(&it.category))
    }
}
