//! Portable monotonic and wall-clock time primitives across Desktop, Mobile, and WebAssembly.
//!
//! On native targets (`Windows`, `macOS`, `Linux`, `Android`, `iOS`), `web_time::Instant` and
//! `web_time::SystemTime` are zero-cost aliases to `std::time::*`. On `wasm32-unknown-unknown`,
//! they safely use `performance.now()` / `Date.now()` instead of panicking with `time not implemented`.

pub use std::time::Duration;
pub use web_time::{Instant, SystemTime, UNIX_EPOCH};
