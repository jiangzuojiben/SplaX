use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Maximum timed pass scopes per frame (`MAX_SCOPES * 2` timestamp slots).
const MAX_SCOPES: u32 = 256;
const MAX_QUERIES: u32 = MAX_SCOPES * 2;
const RING_SLOTS: usize = 3;

#[derive(Clone, Debug)]
pub struct GpuPassTiming {
    pub name: String,
    pub gpu_ms: f32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SlotState {
    Idle,
    /// Copy was encoded into a `CommandEncoder` that may not have been submitted yet.
    Encoded,
    /// Command buffer has definitely been submitted to `queue`; safe to call `map_async` on next `begin_frame`.
    Submitted,
    /// `map_async(Read)` in flight; check `ready` flag.
    Mapping,
}

struct ReadbackSlot {
    buf: wgpu::Buffer,
    state: SlotState,
    ready: Arc<AtomicBool>,
    labels: Vec<&'static str>,
}

struct Inner {
    query_set: wgpu::QuerySet,
    resolve_buf: wgpu::Buffer,
    slots: RefCell<Vec<ReadbackSlot>>,
    active_slot: Cell<Option<usize>>,
    next_query: Cell<u32>,
    current_labels: RefCell<Vec<&'static str>>,
    last_timings: RefCell<Vec<GpuPassTiming>>,
    last_total_ms: Cell<f32>,
}

/// Optional, zero-stall GPU timestamp query profiler.
///
/// Automatically activates whenever the adapter/device enables `wgpu::Features::TIMESTAMP_QUERY`,
/// and degrades to a zero-overhead no-op on WebGPU adapters without timestamp queries.
pub struct GpuTimestampProfiler {
    inner: Option<Inner>,
}

impl GpuTimestampProfiler {
    pub fn new(device: &wgpu::Device) -> Self {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return Self { inner: None };
        }

        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("splax_gpu_timestamp_queries"),
            ty: wgpu::QueryType::Timestamp,
            count: MAX_QUERIES,
        });
        let byte_size = (MAX_QUERIES as u64) * 8;
        let resolve_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("splax_gpu_timestamp_resolve"),
            size: byte_size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut slots = Vec::with_capacity(RING_SLOTS);
        for i in 0..RING_SLOTS {
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("splax_gpu_timestamp_readback_{i}")),
                size: byte_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            slots.push(ReadbackSlot {
                buf,
                state: SlotState::Idle,
                ready: Arc::new(AtomicBool::new(false)),
                labels: Vec::with_capacity(MAX_SCOPES as usize),
            });
        }

        Self {
            inner: Some(Inner {
                query_set,
                resolve_buf,
                slots: RefCell::new(slots),
                active_slot: Cell::new(None),
                next_query: Cell::new(0),
                current_labels: RefCell::new(Vec::with_capacity(MAX_SCOPES as usize)),
                last_timings: RefCell::new(Vec::new()),
                last_total_ms: Cell::new(0.0),
            }),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.inner.is_some()
    }

    /// Harvest completed readback slots (non-blocking) and prepare a fresh slot for the new frame.
    pub fn begin_frame(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let Some(inner) = &self.inner else {
            return;
        };

        // Non-blocking poll so completed GPU readback callbacks fire.
        device.poll(wgpu::Maintain::Poll);

        let period_ns = queue.get_timestamp_period() as f64;
        let mut slots = inner.slots.borrow_mut();

        // 1. Harvest any `Mapping` slots whose callback has fired.
        let mut any_new_map = false;
        for slot in slots.iter_mut() {
            match slot.state {
                SlotState::Submitted => {
                    slot.ready.store(false, Ordering::Release);
                    let flag = slot.ready.clone();
                    slot.buf
                        .slice(..)
                        .map_async(wgpu::MapMode::Read, move |res| {
                            if res.is_ok() {
                                flag.store(true, Ordering::Release);
                            }
                        });
                    slot.state = SlotState::Mapping;
                    any_new_map = true;
                }
                SlotState::Encoded | SlotState::Mapping | SlotState::Idle => {}
            }
        }
        // Poll once more after queuing new maps so already-retired GPU work maps immediately
        // before the next `queue.submit` (avoids wgpu-core 24.0.5 snatch-lock recursion).
        if any_new_map {
            device.poll(wgpu::Maintain::Poll);
        }
        for slot in slots.iter_mut() {
            if slot.state == SlotState::Mapping && slot.ready.load(Ordering::Acquire) {
                {
                    let view = slot.buf.slice(..).get_mapped_range();
                    let raw: &[u64] = bytemuck::cast_slice(&view);
                    let mut out = Vec::with_capacity(slot.labels.len());
                    let mut total_ms = 0.0f32;
                    for (i, &label) in slot.labels.iter().enumerate() {
                        let t0 = raw[i * 2];
                        let t1 = raw[i * 2 + 1];
                        let dt_ms = if t1 >= t0 {
                            (((t1 - t0) as f64) * period_ns / 1_000_000.0) as f32
                        } else {
                            0.0
                        };
                        total_ms += dt_ms;
                        // Merge repeated scopes with the same label (e.g. multi-pass radix sort)
                        if let Some(existing) = out
                            .iter_mut()
                            .find(|e: &&mut GpuPassTiming| e.name == label)
                        {
                            existing.gpu_ms += dt_ms;
                        } else {
                            out.push(GpuPassTiming {
                                name: label.to_string(),
                                gpu_ms: dt_ms,
                            });
                        }
                    }
                    *inner.last_timings.borrow_mut() = out;
                    inner.last_total_ms.set(total_ms);
                }
                slot.buf.unmap();
                slot.labels.clear();
                slot.ready.store(false, Ordering::Release);
                slot.state = SlotState::Idle;
            }
        }

        // 2. Pick an Idle slot for the frame we are about to encode.
        let chosen = slots.iter().position(|s| s.state == SlotState::Idle);
        inner.active_slot.set(chosen);
        inner.next_query.set(0);
        inner.current_labels.borrow_mut().clear();
    }

    fn alloc_pair(&self, label: &'static str) -> Option<(&wgpu::QuerySet, u32, u32)> {
        let inner = self.inner.as_ref()?;
        inner.active_slot.get()?;
        let start = inner.next_query.get();
        if start + 2 > MAX_QUERIES {
            return None;
        }
        inner.next_query.set(start + 2);
        inner.current_labels.borrow_mut().push(label);
        Some((&inner.query_set, start, start + 1))
    }

    pub fn compute_writes(&self, label: &'static str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (query_set, start, end) = self.alloc_pair(label)?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(end),
        })
    }

    pub fn render_writes(&self, label: &'static str) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let (query_set, start, end) = self.alloc_pair(label)?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(end),
        })
    }

    /// Resolve written timestamp queries into the active readback buffer at the end of frame encoding.
    pub fn end_frame(&self, encoder: &mut wgpu::CommandEncoder) {
        let Some(inner) = &self.inner else {
            return;
        };
        let Some(slot_idx) = inner.active_slot.take() else {
            return;
        };
        let count = inner.next_query.get();
        if count == 0 {
            return;
        }
        encoder.resolve_query_set(&inner.query_set, 0..count, &inner.resolve_buf, 0);
        let mut slots = inner.slots.borrow_mut();
        let slot = &mut slots[slot_idx];
        encoder.copy_buffer_to_buffer(&inner.resolve_buf, 0, &slot.buf, 0, (count as u64) * 8);
        slot.labels.clear();
        slot.labels.extend_from_slice(&inner.current_labels.borrow());
        slot.state = SlotState::Encoded;
    }

    /// Notify the profiler that the CommandEncoder containing `end_frame()` has been submitted to `queue`.
    pub fn mark_submitted(&self) {
        let Some(inner) = &self.inner else {
            return;
        };
        let mut slots = inner.slots.borrow_mut();
        for slot in slots.iter_mut() {
            if slot.state == SlotState::Encoded {
                slot.state = SlotState::Submitted;
            }
        }
    }

    pub fn last_timings(&self) -> Vec<GpuPassTiming> {
        match &self.inner {
            Some(inner) => inner.last_timings.borrow().clone(),
            None => Vec::new(),
        }
    }

    pub fn last_total_ms(&self) -> f32 {
        match &self.inner {
            Some(inner) => inner.last_total_ms.get(),
            None => 0.0,
        }
    }
}
