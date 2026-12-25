// CUDA event synchronization, non-blocking transfer stream, and event-guarded
// double-buffered pinned host transfer pools for LowRank CPU offload.
//
// Safety invariants:
// 1. A pinned host buffer is NEVER overwritten, resized, or freed while its
//    associated CUDA transfer event is still in flight.
// 2. Compute stream NEVER reads an asynchronously uploaded tensor before
//    `cuStreamWaitEvent(compute_stream, h2d_done)` orders the H2D transfer.
// 3. Transfer stream NEVER reads a GPU tensor for D2H before
//    `cuStreamWaitEvent(transfer_stream, compute_done)` orders the compute op.
// 4. Every `PendingD2H` keeps a clone of its source GPU tensor alive until
//    `d2h_done` completes, preventing CubeCL's memory pool from reusing the
//    allocation while DMA is still reading it.

use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

use cudarc::driver::result::{event, stream};
use cudarc::driver::sys::{
    CUevent, CUevent_flags, CUevent_wait_flags, CUresult, CUstream, cuEventQuery, cuMemAllocHost_v2,
    cuMemFreeHost, cuMemcpyDtoHAsync_v2, cuMemcpyHtoDAsync_v2,
};

#[cfg(feature = "cublas-gemm")]
use burn::backend::cuda::Cuda as BurnCuda;
#[cfg(feature = "cublas-gemm")]
use cubecl_cuda::CudaServer;

#[cfg(feature = "cublas-gemm")]
fn materialize_cuda_tensor<const D: usize>(
    tensor: Tensor<D>,
) -> Result<burn_cubecl::tensor::CubeTensor, OffloadError> {
    let primitive = tensor
        .without_autodiff()
        .try_into_primitive::<BurnCuda>()
        .map_err(|error| OffloadError::Tensor(format!("cannot access CUDA tensor: {error:?}")))?;
    Ok(primitive
        .client
        .clone()
        .resolve_tensor_float::<burn_cubecl::CubeBackend>(primitive))
}

#[cfg(feature = "cublas-gemm")]
fn is_contiguous_row_major(cube: &burn_cubecl::tensor::CubeTensor) -> bool {
    let shape = cube.meta.shape();
    let strides = cube.meta.strides();
    if shape.len() != strides.len() {
        return false;
    }
    let mut expected = 1usize;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && stride != expected {
            return false;
        }
        expected = expected.saturating_mul(dim);
    }
    true
}

/// Toggleable low-overhead profiler for LowRank CPU offload.
///
/// GPU phase durations (`*_gpu_ms`) are measured with CUDA events
/// (`cuEventElapsedTime`), not CPU wall-clock around async launches.
#[derive(Clone, Debug, Default)]
pub struct OffloadProfile {
    pub enabled: bool,
    pub steps: u64,
    pub forward_gpu_ms: f64,
    pub backward_gpu_ms: f64,
    pub h2d_gpu_ms: f64,
    pub d2h_gpu_ms: f64,
    pub sync_wait_ms: f64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub h2d_count: u64,
    pub d2h_count: u64,
    pub prefetch_issued: u64,
    pub prefetch_hits: u64,
    pub peak_pinned_bytes: usize,
    pub head_bwd_ms: f64,
    pub ckpt_wait_ms: f64,
    pub blk_admit_ms: f64,
    pub blk_recomp_ms: f64,
    pub blk_bwd_ms: f64,
    pub blk_d2h_wait_ms: f64,
    pub emb_bwd_ms: f64,
}

impl OffloadProfile {
    pub fn from_env() -> Self {
        let enabled = matches!(
            std::env::var("OCTOX_OFFLOAD_PROFILE").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
        );
        Self {
            enabled,
            ..Self::default()
        }
    }

    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    pub fn record_h2d(&mut self, bytes: u64) {
        self.h2d_bytes += bytes;
        self.h2d_count += 1;
    }

    pub fn record_d2h(&mut self, bytes: u64) {
        self.d2h_bytes += bytes;
        self.d2h_count += 1;
    }
}

/// RAII wrapper around a CUDA driver event (`CUevent`).
pub struct CudaEventHandle {
    raw: CUevent,
}

// SAFETY: `CUevent` is a CUDA driver handle safe to send/share across threads.
unsafe impl Send for CudaEventHandle {}
unsafe impl Sync for CudaEventHandle {}

/// Retains and sets the CUDA primary context for device 0 on the calling thread,
/// matching `cubecl-cuda` (`runtime.rs:118-119`). Safe to call repeatedly.
fn ensure_cuda_primary_ctx() -> Result<(), OffloadError> {
    cudarc::driver::result::init()
        .map_err(|e| OffloadError::Tensor(format!("cuInit failed: {e}")))?;
    let dev = cudarc::driver::result::device::get(0)
        .map_err(|e| OffloadError::Tensor(format!("cuDeviceGet(0) failed: {e}")))?;
    let ctx = unsafe { cudarc::driver::result::primary_ctx::retain(dev) }
        .map_err(|e| OffloadError::Tensor(format!("cuDevicePrimaryCtxRetain failed: {e}")))?;
    unsafe { cudarc::driver::result::ctx::set_current(ctx) }
        .map_err(|e| OffloadError::Tensor(format!("cuCtxSetCurrent failed: {e}")))?;
    Ok(())
}

impl CudaEventHandle {
    /// Creates an event with timing enabled (required for `cuEventElapsedTime`).
    pub fn new_timed() -> Result<Self, OffloadError> {
        ensure_cuda_primary_ctx()?;
        let raw = event::create(CUevent_flags::CU_EVENT_DEFAULT)
            .map_err(|e| OffloadError::Tensor(format!("cuEventCreate failed: {e}")))?;
        Ok(Self { raw })
    }

    /// Creates a lightweight synchronization-only event (no GPU timestamping overhead).
    pub fn new_sync_only() -> Result<Self, OffloadError> {
        ensure_cuda_primary_ctx()?;
        let raw = event::create(CUevent_flags::CU_EVENT_DISABLE_TIMING)
            .map_err(|e| OffloadError::Tensor(format!("cuEventCreate failed: {e}")))?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> CUevent {
        self.raw
    }

    pub fn record(&self, s: CUstream) -> Result<(), OffloadError> {
        // SAFETY: `self.raw` is a live event owned by `self`, and `s` is a valid stream.
        unsafe { event::record(self.raw, s) }
            .map_err(|e| OffloadError::Tensor(format!("cuEventRecord failed: {e}")))
    }

    pub fn wait_on_stream(&self, s: CUstream) -> Result<(), OffloadError> {
        // SAFETY: `self.raw` is a live event owned by `self`, and `s` is a valid stream.
        unsafe { stream::wait_event(s, self.raw, CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT) }
            .map_err(|e| OffloadError::Tensor(format!("cuStreamWaitEvent failed: {e}")))
    }

    pub fn is_complete(&self) -> Result<bool, OffloadError> {
        // SAFETY: `self.raw` is a live event owned by `self`.
        let status = unsafe { cuEventQuery(self.raw) };
        match status {
            CUresult::CUDA_SUCCESS => Ok(true),
            CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            other => Err(OffloadError::Tensor(format!(
                "cuEventQuery failed: {other:?}"
            ))),
        }
    }

    pub fn synchronize(&self) -> Result<(), OffloadError> {
        // SAFETY: `self.raw` is a live event owned by `self`.
        unsafe { event::synchronize(self.raw) }
            .map_err(|e| OffloadError::Tensor(format!("cuEventSynchronize failed: {e}")))
    }

    pub fn elapsed_ms(&self, end: &Self) -> Result<f64, OffloadError> {
        // SAFETY: both events are live and recorded with timing enabled.
        let ms = unsafe { event::elapsed(self.raw, end.raw) }
            .map_err(|e| OffloadError::Tensor(format!("cuEventElapsedTime failed: {e}")))?;
        Ok((ms as f64).max(0.0))
    }
}

impl Drop for CudaEventHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: `self.raw` is uniquely owned by `self` and destroyed once.
            let _ = unsafe { event::destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// RAII wrapper around a dedicated non-blocking CUDA transfer stream.
pub struct CudaTransferStream {
    raw: CUstream,
}

// SAFETY: `CUstream` is a CUDA driver handle safe to send/share across threads.
unsafe impl Send for CudaTransferStream {}
unsafe impl Sync for CudaTransferStream {}

impl CudaTransferStream {
    pub fn new_non_blocking() -> Result<Self, OffloadError> {
        ensure_cuda_primary_ctx()?;
        let raw = stream::create(stream::StreamKind::NonBlocking)
            .map_err(|e| OffloadError::Tensor(format!("cuStreamCreate failed: {e}")))?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> CUstream {
        self.raw
    }

    pub fn synchronize(&self) -> Result<(), OffloadError> {
        // SAFETY: `self.raw` is a live stream owned by `self`.
        unsafe { stream::synchronize(self.raw) }
            .map_err(|e| OffloadError::Tensor(format!("cuStreamSynchronize failed: {e}")))
    }
}

impl Drop for CudaTransferStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: drain pending transfers before destroying the stream.
            let _ = unsafe { stream::synchronize(self.raw) };
            let _ = unsafe { stream::destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

/// Page-locked (pinned) FP32 host buffer paired with its completion event.
///
/// Enforces the invariant that the buffer cannot be written, resized, or freed
/// while a CUDA async DMA transfer referencing it is still in flight.
pub struct PinnedHostBuffer {
    ptr: *mut f32,
    cap_elems: usize,
    pub done_event: CudaEventHandle,
    pub start_event: Option<CudaEventHandle>,
    pub in_flight: bool,
    pub borrowed: bool,
    pub valid_elems: usize,
}

// SAFETY: `ptr` points to CUDA-allocated pinned host memory uniquely owned by this struct.
unsafe impl Send for PinnedHostBuffer {}

impl PinnedHostBuffer {
    pub fn new(cap_elems: usize, timed: bool) -> Result<Self, OffloadError> {
        ensure_cuda_primary_ctx()?;
        let cap_elems = cap_elems.max(1);
        let bytes = cap_elems
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| OffloadError::Tensor("pinned buffer size overflow".to_owned()))?;
        let mut raw_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `raw_ptr` is a valid out-pointer; `bytes > 0`.
        let status = unsafe { cuMemAllocHost_v2(&mut raw_ptr, bytes) };
        if status != CUresult::CUDA_SUCCESS || raw_ptr.is_null() {
            return Err(OffloadError::Tensor(format!(
                "cuMemAllocHost_v2({bytes} bytes) failed: {status:?}"
            )));
        }
        let done_event = if timed {
            CudaEventHandle::new_timed()?
        } else {
            CudaEventHandle::new_sync_only()?
        };
        let start_event = if timed {
            Some(CudaEventHandle::new_timed()?)
        } else {
            None
        };
        Ok(Self {
            ptr: raw_ptr.cast::<f32>(),
            cap_elems,
            done_event,
            start_event,
            in_flight: false,
            borrowed: false,
            valid_elems: 0,
        })
    }

    pub fn byte_capacity(&self) -> usize {
        self.cap_elems * std::mem::size_of::<f32>()
    }

    /// Marks an in-flight buffer ready when `done_event.is_complete()` has already
    /// returned `Ok(true)`, avoiding a redundant `cuEventSynchronize` call.
    pub fn mark_ready_already_complete(
        &mut self,
        profile: &mut OffloadProfile,
    ) -> Result<Option<f64>, OffloadError> {
        if !self.in_flight {
            return Ok(None);
        }
        let gpu_ms = if profile.enabled {
            if let Some(start) = &self.start_event {
                Some(start.elapsed_ms(&self.done_event)?)
            } else {
                None
            }
        } else {
            None
        };
        self.in_flight = false;
        Ok(gpu_ms)
    }

    /// Waits for any in-flight transfer referencing this buffer to finish.
    pub fn wait_ready(&mut self, profile: &mut OffloadProfile) -> Result<Option<f64>, OffloadError> {
        if !self.in_flight {
            return Ok(None);
        }
        // Fast path: skip cuEventSynchronize if the event is already signaled.
        if self.done_event.is_complete()? {
            return self.mark_ready_already_complete(profile);
        }
        let wait_start = if profile.enabled {
            Some(Instant::now())
        } else {
            None
        };
        self.done_event.synchronize()?;
        if let Some(t0) = wait_start {
            profile.sync_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }
        let gpu_ms = if profile.enabled {
            if let Some(start) = &self.start_event {
                Some(start.elapsed_ms(&self.done_event)?)
            } else {
                None
            }
        } else {
            None
        };
        self.in_flight = false;
        Ok(gpu_ms)
    }

    /// Ensures this buffer can hold at least `min_elems` FP32 values.
    /// Must only be called when `!self.in_flight` (or after `wait_ready`).
    pub fn ensure_capacity(
        &mut self,
        min_elems: usize,
        profile: &mut OffloadProfile,
    ) -> Result<(), OffloadError> {
        debug_assert!(
            !self.in_flight,
            "cannot resize a pinned host buffer while its CUDA transfer event is in flight"
        );
        if self.cap_elems >= min_elems {
            return Ok(());
        }
        let new_cap = min_elems.next_power_of_two().max(self.cap_elems.saturating_mul(2));
        let new_bytes = new_cap
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| OffloadError::Tensor("pinned buffer size overflow".to_owned()))?;
        let mut raw_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: allocates a fresh pinned buffer before freeing the old one.
        let status = unsafe { cuMemAllocHost_v2(&mut raw_ptr, new_bytes) };
        if status != CUresult::CUDA_SUCCESS || raw_ptr.is_null() {
            return Err(OffloadError::Tensor(format!(
                "cuMemAllocHost_v2({new_bytes} bytes) failed: {status:?}"
            )));
        }
        if !self.ptr.is_null() {
            // SAFETY: `!self.in_flight` guarantees no GPU DMA references `self.ptr`.
            let _ = unsafe { cuMemFreeHost(self.ptr.cast::<c_void>()) };
        }
        self.ptr = raw_ptr.cast::<f32>();
        self.cap_elems = new_cap;
        let _ = profile;
        Ok(())
    }

    /// Copies `src` into pinned host memory. Requires `!self.in_flight`.
    pub fn copy_from_slice(&mut self, src: &[f32]) {
        debug_assert!(!self.in_flight);
        debug_assert!(src.len() <= self.cap_elems);
        // SAFETY: `self.ptr` has capacity >= `src.len()`, no GPU DMA is active, non-overlapping.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.ptr, src.len());
        }
        self.valid_elems = src.len();
    }

    /// Returns a read-only view of the `valid_elems` written by the completed D2H transfer.
    pub fn as_slice(&self) -> &[f32] {
        debug_assert!(!self.in_flight);
        // SAFETY: caller waited on `done_event`, so `valid_elems` are initialized and owned.
        unsafe { std::slice::from_raw_parts(self.ptr, self.valid_elems) }
    }

    #[inline]
    pub fn raw_ptr(&self) -> *mut f32 {
        self.ptr
    }

    #[inline]
    pub fn raw_const_ptr(&self) -> *const f32 {
        self.ptr.cast_const()
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        if self.in_flight {
            // SAFETY: wait for any in-flight DMA before freeing host memory.
            let _ = self.done_event.synchronize();
            self.in_flight = false;
        }
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `cuMemAllocHost_v2` and is no longer in flight.
            let _ = unsafe { cuMemFreeHost(self.ptr.cast::<c_void>()) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Multi-slot pinned buffer pool with event-guarded reuse (double-buffered by default).
pub struct DoubleBufferedTransferPool {
    slots: Vec<PinnedHostBuffer>,
    next_cursor: usize,
    timed: bool,
    is_h2d: bool,
}

impl DoubleBufferedTransferPool {
    pub fn new(num_slots: usize, initial_elems: usize, timed: bool, is_h2d: bool) -> Result<Self, OffloadError> {
        let count = num_slots.max(2);
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(PinnedHostBuffer::new(initial_elems, timed)?);
        }
        Ok(Self {
            slots,
            next_cursor: 0,
            timed,
            is_h2d,
        })
    }

    pub fn total_pinned_bytes(&self) -> usize {
        self.slots.iter().map(PinnedHostBuffer::byte_capacity).sum()
    }

    /// Acquires a free pinned buffer slot ready for at least `min_elems` FP32 values.
    ///
    /// First scans for any slot whose transfer event has already completed (non-blocking).
    /// Only if all slots are still busy does it wait on the round-robin slot's event.
    pub fn acquire_slot(
        &mut self,
        min_elems: usize,
        profile: &mut OffloadProfile,
    ) -> Result<usize, OffloadError> {
        let n = self.slots.len();
        let mut chosen = None;
        for offset in 0..n {
            let idx = (self.next_cursor + offset) % n;
            if self.slots[idx].borrowed {
                continue;
            }
            let ready = if !self.slots[idx].in_flight {
                true
            } else {
                match self.slots[idx].done_event.is_complete() {
                    Ok(true) => {
                        let gpu_ms = self.slots[idx].mark_ready_already_complete(profile)?;
                        if let Some(ms) = gpu_ms {
                            if self.is_h2d {
                                profile.h2d_gpu_ms += ms;
                            } else {
                                profile.d2h_gpu_ms += ms;
                            }
                        }
                        true
                    }
                    Ok(false) => false,
                    Err(e) => return Err(e),
                }
            };
            if ready {
                chosen = Some(idx);
                break;
            }
        }
        let idx = match chosen {
            Some(i) => i,
            None => {
                // Prefer waiting on an unborrowed in-flight slot; if every slot is
                // currently borrowed by a live PendingD2H (e.g. deep models with many
                // layers), grow the pool so live handles are never aliased or overwritten.
                let mut wait_idx = None;
                for offset in 0..n {
                    let i = (self.next_cursor + offset) % n;
                    if !self.slots[i].borrowed {
                        wait_idx = Some(i);
                        break;
                    }
                }
                if let Some(i) = wait_idx {
                    let gpu_ms = self.slots[i].wait_ready(profile)?;
                    if let Some(ms) = gpu_ms {
                        if self.is_h2d {
                            profile.h2d_gpu_ms += ms;
                        } else {
                            profile.d2h_gpu_ms += ms;
                        }
                    }
                    i
                } else {
                    let new_idx = self.slots.len();
                    self.slots.push(PinnedHostBuffer::new(min_elems, self.timed)?);
                    new_idx
                }
            }
        };
        self.slots[idx].ensure_capacity(min_elems, profile)?;
        let total = self.total_pinned_bytes();
        if total > profile.peak_pinned_bytes {
            profile.peak_pinned_bytes = total;
        }
        self.next_cursor = (idx + 1) % self.slots.len();
        Ok(idx)
    }

    pub fn slot(&self, idx: usize) -> &PinnedHostBuffer {
        &self.slots[idx]
    }

    pub fn slot_mut(&mut self, idx: usize) -> &mut PinnedHostBuffer {
        &mut self.slots[idx]
    }

    /// Synchronizes all in-flight slots and accumulates any pending GPU timings.
    pub fn drain_all(&mut self, profile: &mut OffloadProfile) -> Result<(), OffloadError> {
        for slot in &mut self.slots {
            if slot.in_flight {
                let gpu_ms = slot.wait_ready(profile)?;
                if let Some(ms) = gpu_ms {
                    if self.is_h2d {
                        profile.h2d_gpu_ms += ms;
                    } else {
                        profile.d2h_gpu_ms += ms;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn is_timed(&self) -> bool {
        self.timed
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }
}

/// Type-erased guard keeping a source GPU tensor alive until its async D2H finishes.
pub enum GpuTensorGuard {
    T1(Tensor<1>),
    T2(Tensor<2>),
    T3(Tensor<3>),
    None,
}

/// Handle representing one in-flight asynchronous D2H copy into a pinned host slot.
pub struct PendingD2H {
    slot_idx: usize,
    elems: usize,
    fallback_data: Option<Vec<f32>>,
    _gpu_guard: GpuTensorGuard,
}

/// Per-model CUDA transfer & event synchronization manager.
pub struct OffloadCudaContext {
    pub transfer_stream: CudaTransferStream,
    pub h2d_pool: DoubleBufferedTransferPool,
    pub d2h_pool: DoubleBufferedTransferPool,
    pub compute_done_event: CudaEventHandle,
    pub phase_start_event: Option<CudaEventHandle>,
    pub phase_end_event: Option<CudaEventHandle>,
    pub profile: OffloadProfile,
}

impl OffloadCudaContext {
    pub fn new(profile: OffloadProfile) -> Result<Self, OffloadError> {
        let timed = profile.enabled;
        let transfer_stream = CudaTransferStream::new_non_blocking()?;
        // Pre-allocate generous pinned pools so H2D prefetching of multiple 4-factor
        // experts and D2H streaming of backward gradients never stall on slot reuse
        // or incur `cuMemAllocHost_v2`/`cuMemFreeHost` growth churn mid-step.
        let h2d_pool = DoubleBufferedTransferPool::new(16, 256 * 1024, timed, true)?;
        let d2h_pool = DoubleBufferedTransferPool::new(32, 256 * 1024, timed, false)?;
        let compute_done_event = CudaEventHandle::new_sync_only()?;
        let (phase_start_event, phase_end_event) = if timed {
            (
                Some(CudaEventHandle::new_timed()?),
                Some(CudaEventHandle::new_timed()?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            transfer_stream,
            h2d_pool,
            d2h_pool,
            compute_done_event,
            phase_start_event,
            phase_end_event,
            profile,
        })
    }

    /// Waits for all in-flight async H2D/D2H transfers to finish.
    pub fn drain_transfers(&mut self) -> Result<(), OffloadError> {
        self.h2d_pool.drain_all(&mut self.profile)?;
        self.d2h_pool.drain_all(&mut self.profile)?;
        Ok(())
    }

    /// Asynchronously uploads an FP32 slice from CPU RAM into a newly allocated GPU tensor
    /// using the dedicated non-blocking transfer stream and event-guarded pinned memory.
    ///
    /// Returns immediately after ordering `compute_stream` to wait on `h2d_done`.
    #[cfg(feature = "cublas-gemm")]
    pub fn upload_f32_async<const D: usize>(
        &mut self,
        values: &[f32],
        shape: [usize; D],
        device: &Device,
    ) -> Result<Tensor<D>, OffloadError> {
        let (t, _) = self.upload_f32_async_inner(values, shape, device, false)?;
        Ok(t)
    }

    /// Launches an async H2D transfer on `transfer_stream` WITHOUT immediately ordering
    /// `compute_stream` to wait on `h2d_done`. Returns `(tensor, Some(done_event_raw))`.
    /// Caller MUST call `wait_h2d_events_on_compute` before any compute kernel reads `tensor`.
    #[cfg(feature = "cublas-gemm")]
    pub fn upload_f32_prefetch<const D: usize>(
        &mut self,
        values: &[f32],
        shape: [usize; D],
        device: &Device,
    ) -> Result<(Tensor<D>, Option<usize>), OffloadError> {
        self.upload_f32_async_inner(values, shape, device, true)
    }

    /// Orders `compute_stream` to wait on all deferred H2D completion events so
    /// subsequent compute kernels safely observe prefetched GPU tensors.
    #[cfg(feature = "cublas-gemm")]
    pub fn wait_h2d_events_on_compute(
        &mut self,
        events: &[usize],
        anchor: &Tensor<2>,
    ) -> Result<(), OffloadError> {
        if events.is_empty() {
            return Ok(());
        }
        // Fast path: skip locking/flushing CubeCL's server thread for H2D events
        // that have already completed on the transfer stream.
        let mut pending: Vec<usize> = Vec::with_capacity(events.len());
        for &ev in events {
            let status = unsafe { cuEventQuery(ev as CUevent) };
            match status {
                CUresult::CUDA_SUCCESS => {}
                CUresult::CUDA_ERROR_NOT_READY => pending.push(ev),
                other => {
                    return Err(OffloadError::Tensor(format!(
                        "cuEventQuery failed during prefetch wait: {other:?}"
                    )));
                }
            }
        }
        if pending.is_empty() {
            return Ok(());
        }
        let cube = match materialize_cuda_tensor(anchor.clone()) {
            Ok(c) => c,
            Err(_) => {
                // Conservative fallback if tensor handle is unavailable.
                return self.drain_transfers();
            }
        };
        let handle = cube.handle.clone();
        let client = cube.client.clone();
        let evs = pending;
        let res = client.execute_on_server::<CudaServer, _, _>(move |server, stream_id| {
            server.with_cublas_buffers(
                stream_id,
                [handle.clone(), handle.clone(), handle],
                move |_cublas, compute_stream, _pointers| {
                    unsafe {
                        for ev in evs {
                            cudarc::driver::result::stream::wait_event(
                                compute_stream,
                                ev as CUevent,
                                CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
                            )
                            .map_err(|e| format!("cuStreamWaitEvent(compute <- prefetch): {e}"))?;
                        }
                    }
                    Ok(())
                },
            )
        });
        match res {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => Err(OffloadError::Tensor(format!("wait_h2d_events_on_compute: {e}"))),
            Err(e) => Err(OffloadError::Tensor(format!("wait_h2d_events_on_compute: {e:?}"))),
        }
    }

    #[cfg(feature = "cublas-gemm")]
    fn upload_f32_async_inner<const D: usize>(
        &mut self,
        values: &[f32],
        shape: [usize; D],
        device: &Device,
        defer_wait: bool,
    ) -> Result<(Tensor<D>, Option<usize>), OffloadError> {
        let expected: usize = shape.iter().product();
        if values.len() != expected {
            return Err(OffloadError::InvalidParameter(format!(
                "upload_f32_async length mismatch: expected {expected}, got {}",
                values.len()
            )));
        }
        let tensor = Tensor::<D>::empty(shape, device);
        let byte_len = values.len() * std::mem::size_of::<f32>();

        let cube = match materialize_cuda_tensor(tensor.clone()) {
            Ok(c) if is_contiguous_row_major(&c) => c,
            _ => {
                self.profile.record_h2d(byte_len as u64);
                return Ok((
                    Tensor::<D>::from_data(TensorData::new(values.to_vec(), shape), device),
                    None,
                ));
            }
        };
        let handle = cube.handle.clone();
        let client = cube.client.clone();

        let slot_idx = self.h2d_pool.acquire_slot(values.len(), &mut self.profile)?;
        let slot = self.h2d_pool.slot_mut(slot_idx);
        slot.copy_from_slice(values);
        let pinned_ptr = slot.raw_const_ptr() as usize;
        let done_raw = slot.done_event.raw() as usize;
        let start_raw = slot.start_event.as_ref().map(|e| e.raw() as usize);
        let comp_ready_raw = self.compute_done_event.raw() as usize;
        let t_stream = self.transfer_stream.raw() as usize;
        let timed = self.profile.enabled;

        let res = client.execute_on_server::<CudaServer, _, _>(move |server, stream_id| {
            server.with_cublas_buffers(
                stream_id,
                [handle.clone(), handle.clone(), handle],
                move |_cublas, compute_stream, pointers| {
                    let dst_ptr = pointers[2];
                    let t_stream = t_stream as CUstream;
                    let comp_ready_raw = comp_ready_raw as CUevent;
                    let done_raw = done_raw as CUevent;
                    let pinned_ptr = pinned_ptr as *const c_void;
                    unsafe {
                        // Safety invariant: order `t_stream` strictly AFTER `compute_stream`
                        // finishes allocating / releasing `dst_ptr` before writing via H2D DMA.
                        cudarc::driver::result::event::record(comp_ready_raw, compute_stream)
                            .map_err(|e| format!("cuEventRecord(compute_ready): {e}"))?;
                        cudarc::driver::result::stream::wait_event(
                            t_stream,
                            comp_ready_raw,
                            CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
                        )
                        .map_err(|e| format!("cuStreamWaitEvent(transfer <- compute): {e}"))?;
                        if timed && let Some(s_ev) = start_raw {
                            cudarc::driver::result::event::record(s_ev as CUevent, t_stream)
                                .map_err(|e| format!("cuEventRecord(h2d start): {e}"))?;
                        }
                        let st = cuMemcpyHtoDAsync_v2(dst_ptr, pinned_ptr, byte_len, t_stream);
                        if st != CUresult::CUDA_SUCCESS {
                            return Err(format!("cuMemcpyHtoDAsync_v2 failed: {st:?}"));
                        }
                        cudarc::driver::result::event::record(done_raw, t_stream)
                            .map_err(|e| format!("cuEventRecord(h2d done): {e}"))?;
                        if !defer_wait {
                            // Safety invariant: order `compute_stream` strictly AFTER `h2d_done`
                            // before any compute kernel reads `dst_ptr`.
                            cudarc::driver::result::stream::wait_event(
                                compute_stream,
                                done_raw,
                                CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
                            )
                            .map_err(|e| format!("cuStreamWaitEvent(compute <- h2d): {e}"))?;
                        }
                    }
                    Ok(())
                },
            )
        });
        match res {
            Ok(Ok(())) => {
                slot.in_flight = true;
                self.profile.record_h2d(byte_len as u64);
                Ok((tensor, if defer_wait { Some(done_raw) } else { None }))
            }
            Ok(Err(_)) | Err(_) => {
                // Safe fallback if CubeCL backend dispatch isn't CUDA (e.g. non-CUDA check).
                self.profile.record_h2d(byte_len as u64);
                Ok((
                    Tensor::<D>::from_data(TensorData::new(values.to_vec(), shape), device),
                    None,
                ))
            }
        }
    }

    #[cfg(not(feature = "cublas-gemm"))]
    pub fn upload_f32_async<const D: usize>(
        &mut self,
        values: &[f32],
        shape: [usize; D],
        device: &Device,
    ) -> Result<Tensor<D>, OffloadError> {
        let byte_len = (values.len() * std::mem::size_of::<f32>()) as u64;
        self.profile.record_h2d(byte_len);
        Ok(Tensor::<D>::from_data(
            TensorData::new(values.to_vec(), shape),
            device,
        ))
    }

    #[cfg(not(feature = "cublas-gemm"))]
    pub fn upload_f32_prefetch<const D: usize>(
        &mut self,
        values: &[f32],
        shape: [usize; D],
        device: &Device,
    ) -> Result<(Tensor<D>, Option<usize>), OffloadError> {
        let t = self.upload_f32_async(values, shape, device)?;
        Ok((t, None))
    }

    #[cfg(not(feature = "cublas-gemm"))]
    pub fn wait_h2d_events_on_compute(
        &mut self,
        _events: &[usize],
        _anchor: &Tensor<2>,
    ) -> Result<(), OffloadError> {
        Ok(())
    }

    /// Enqueues an asynchronous D2H copy of `tensor` onto the dedicated transfer stream,
    /// ordered after CubeCL's compute stream via `cuEventRecord` + `cuStreamWaitEvent`.
    ///
    /// Keeps `guard` alive inside the returned `PendingD2H` until `finish_d2h` completes.
    #[cfg(feature = "cublas-gemm")]
    pub fn enqueue_d2h_async<const D: usize>(
        &mut self,
        tensor: Tensor<D>,
        guard: GpuTensorGuard,
    ) -> Result<PendingD2H, OffloadError> {
        let dims = tensor.dims();
        let elems: usize = dims.iter().product();
        let byte_len = elems * std::mem::size_of::<f32>();

        let cube = match materialize_cuda_tensor(tensor.clone()) {
            Ok(c) if is_contiguous_row_major(&c) => c,
            _ => {
                let data = read_tensor_vec(tensor)?;
                self.profile.record_d2h(byte_len as u64);
                return Ok(PendingD2H {
                    slot_idx: 0,
                    elems,
                    fallback_data: Some(data),
                    _gpu_guard: GpuTensorGuard::None,
                });
            }
        };
        let handle = cube.handle.clone();
        let client = cube.client.clone();

        let slot_idx = self.d2h_pool.acquire_slot(elems, &mut self.profile)?;
        let slot = self.d2h_pool.slot_mut(slot_idx);
        slot.valid_elems = elems;
        let pinned_ptr = slot.raw_ptr() as usize;
        let done_raw = slot.done_event.raw() as usize;
        let start_raw = slot.start_event.as_ref().map(|e| e.raw() as usize);
        let comp_done_raw = self.compute_done_event.raw() as usize;
        let t_stream = self.transfer_stream.raw() as usize;
        let timed = self.profile.enabled;

        let res = client.execute_on_server::<CudaServer, _, _>(move |server, stream_id| {
            server.with_cublas_buffers(
                stream_id,
                [handle.clone(), handle.clone(), handle],
                move |_cublas, compute_stream, pointers| {
                    let src_ptr = pointers[0];
                    let t_stream = t_stream as CUstream;
                    let comp_done_raw = comp_done_raw as CUevent;
                    let done_raw = done_raw as CUevent;
                    let pinned_ptr = pinned_ptr as *mut c_void;
                    unsafe {
                        cudarc::driver::result::event::record(comp_done_raw, compute_stream)
                            .map_err(|e| format!("cuEventRecord(compute_done): {e}"))?;
                        cudarc::driver::result::stream::wait_event(
                            t_stream,
                            comp_done_raw,
                            CUevent_wait_flags::CU_EVENT_WAIT_DEFAULT,
                        )
                        .map_err(|e| format!("cuStreamWaitEvent(transfer <- compute): {e}"))?;
                        if timed && let Some(s_ev) = start_raw {
                            cudarc::driver::result::event::record(s_ev as CUevent, t_stream)
                                .map_err(|e| format!("cuEventRecord(d2h start): {e}"))?;
                        }
                        let st = cuMemcpyDtoHAsync_v2(pinned_ptr, src_ptr, byte_len, t_stream);
                        if st != CUresult::CUDA_SUCCESS {
                            return Err(format!("cuMemcpyDtoHAsync_v2 failed: {st:?}"));
                        }
                        cudarc::driver::result::event::record(done_raw, t_stream)
                            .map_err(|e| format!("cuEventRecord(d2h done): {e}"))?;
                    }
                    Ok(())
                },
            )
        });
        match res {
            Ok(Ok(())) => {
                slot.in_flight = true;
                slot.borrowed = true;
                self.profile.record_d2h(byte_len as u64);
                Ok(PendingD2H {
                    slot_idx,
                    elems,
                    fallback_data: None,
                    _gpu_guard: guard,
                })
            }
            Ok(Err(_)) | Err(_) => {
                let data = read_tensor_vec(tensor)?;
                self.profile.record_d2h(byte_len as u64);
                Ok(PendingD2H {
                    slot_idx,
                    elems,
                    fallback_data: Some(data),
                    _gpu_guard: GpuTensorGuard::None,
                })
            }
        }
    }

    #[cfg(not(feature = "cublas-gemm"))]
    pub fn enqueue_d2h_async<const D: usize>(
        &mut self,
        tensor: Tensor<D>,
        _guard: GpuTensorGuard,
    ) -> Result<PendingD2H, OffloadError> {
        let data = read_tensor_vec(tensor)?;
        let byte_len = (data.len() * std::mem::size_of::<f32>()) as u64;
        self.profile.record_d2h(byte_len);
        Ok(PendingD2H {
            slot_idx: 0,
            elems: data.len(),
            fallback_data: Some(data),
            _gpu_guard: GpuTensorGuard::None,
        })
    }

    /// Non-blocking poll: returns `Ok(true)` if `pending`'s D2H transfer has completed
    /// (or is a synchronous fallback) without calling `cuEventSynchronize`.
    pub fn is_d2h_complete(&self, pending: &PendingD2H) -> Result<bool, OffloadError> {
        if pending.fallback_data.is_some() {
            return Ok(true);
        }
        let slot = self.d2h_pool.slot(pending.slot_idx);
        if !slot.in_flight {
            return Ok(true);
        }
        slot.done_event.is_complete()
    }

    /// Waits for `pending` D2H completion event and runs `f` on the pinned FP32 slice
    /// without allocating an intermediate `Vec<f32>`.
    pub fn finish_d2h_with<R>(
        &mut self,
        pending: PendingD2H,
        f: impl FnOnce(&[f32]) -> R,
    ) -> Result<R, OffloadError> {
        if let Some(data) = pending.fallback_data {
            return Ok(f(&data));
        }
        let slot = self.d2h_pool.slot_mut(pending.slot_idx);
        let gpu_ms = slot.wait_ready(&mut self.profile)?;
        if let Some(ms) = gpu_ms {
            self.profile.d2h_gpu_ms += ms;
        }
        let slice = &slot.as_slice()[..pending.elems];
        let out = f(slice);
        slot.borrowed = false;
        drop(pending._gpu_guard);
        Ok(out)
    }

    /// Waits for `pending` D2H completion event and returns an owned `Vec<f32>`.
    pub fn finish_d2h_vec(&mut self, pending: PendingD2H) -> Result<Vec<f32>, OffloadError> {
        if let Some(data) = pending.fallback_data {
            return Ok(data);
        }
        self.finish_d2h_with(pending, |slice| slice.to_vec())
    }
}

/// Helper to enqueue a `Tensor<D>` for async D2H with an appropriately typed GPU guard.
pub fn enqueue_d2h_t1(
    ctx: &mut OffloadCudaContext,
    t: Tensor<1>,
) -> Result<PendingD2H, OffloadError> {
    let g = GpuTensorGuard::T1(t.clone());
    ctx.enqueue_d2h_async(t, g)
}

pub fn enqueue_d2h_t2(
    ctx: &mut OffloadCudaContext,
    t: Tensor<2>,
) -> Result<PendingD2H, OffloadError> {
    let g = GpuTensorGuard::T2(t.clone());
    ctx.enqueue_d2h_async(t, g)
}

pub fn enqueue_d2h_t3(
    ctx: &mut OffloadCudaContext,
    t: Tensor<3>,
) -> Result<PendingD2H, OffloadError> {
    let g = GpuTensorGuard::T3(t.clone());
    ctx.enqueue_d2h_async(t, g)
}
