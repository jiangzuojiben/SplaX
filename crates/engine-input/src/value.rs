use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Value dimensionality of an Enhanced Input Action.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum InputValueType {
    #[default]
    Digital,
    Axis1D,
    Axis2D,
    Axis3D,
}

/// Polymorphic value produced by bindings, composites, and modifiers (`[x, y, z]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InputValue {
    pub value_type: InputValueType,
    pub raw: [f32; 3],
}

impl InputValue {
    pub fn zero(value_type: InputValueType) -> Self {
        Self {
            value_type,
            raw: [0.0; 3],
        }
    }

    pub fn digital(active: bool) -> Self {
        Self {
            value_type: InputValueType::Digital,
            raw: [if active { 1.0 } else { 0.0 }, 0.0, 0.0],
        }
    }

    pub fn axis1d(x: f32) -> Self {
        Self {
            value_type: InputValueType::Axis1D,
            raw: [sanitize(x), 0.0, 0.0],
        }
    }

    pub fn axis2d(x: f32, y: f32) -> Self {
        Self {
            value_type: InputValueType::Axis2D,
            raw: [sanitize(x), sanitize(y), 0.0],
        }
    }

    pub fn axis3d(x: f32, y: f32, z: f32) -> Self {
        Self {
            value_type: InputValueType::Axis3D,
            raw: [sanitize(x), sanitize(y), sanitize(z)],
        }
    }

    /// Convert/coerce this value to the target action's dimensionality.
    pub fn coerce(self, target: InputValueType) -> Self {
        match target {
            InputValueType::Digital => Self::digital(self.magnitude() > 0.0),
            InputValueType::Axis1D => Self::axis1d(self.raw[0]),
            InputValueType::Axis2D => Self::axis2d(self.raw[0], self.raw[1]),
            InputValueType::Axis3D => Self::axis3d(self.raw[0], self.raw[1], self.raw[2]),
        }
    }

    /// Euclidean magnitude across active components.
    pub fn magnitude(self) -> f32 {
        match self.value_type {
            InputValueType::Digital | InputValueType::Axis1D => self.raw[0].abs(),
            InputValueType::Axis2D => (self.raw[0] * self.raw[0] + self.raw[1] * self.raw[1]).sqrt(),
            InputValueType::Axis3D => {
                (self.raw[0] * self.raw[0] + self.raw[1] * self.raw[1] + self.raw[2] * self.raw[2])
                    .sqrt()
            }
        }
    }

    pub fn is_actuated(self, threshold: f32) -> bool {
        let th = if threshold.is_finite() {
            threshold.max(1e-5)
        } else {
            0.5
        };
        self.magnitude() >= th
    }

    pub fn as_bool(self) -> bool {
        self.magnitude() >= 0.5
    }

    pub fn as_axis1d(self) -> f32 {
        sanitize(self.raw[0])
    }

    pub fn as_axis2d(self) -> [f32; 2] {
        [sanitize(self.raw[0]), sanitize(self.raw[1])]
    }

    pub fn as_axis3d(self) -> [f32; 3] {
        [sanitize(self.raw[0]), sanitize(self.raw[1]), sanitize(self.raw[2])]
    }

    /// Combine two values from multiple bindings targeting the same action (additive, clamped for analog sticks if needed).
    pub fn combine_add(self, other: Self) -> Self {
        Self {
            value_type: self.value_type,
            raw: [
                sanitize(self.raw[0] + other.raw[0]),
                sanitize(self.raw[1] + other.raw[1]),
                sanitize(self.raw[2] + other.raw[2]),
            ],
        }
    }
}

#[inline]
pub fn sanitize(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}
