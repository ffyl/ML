// Controlled shared CPU thread pool and SIMD (AVX2) kernels for LowRank CPU offload
// optimizer (`CpuAdamW`) and global L2 gradient norm / clipping.
//
// Zero external dependencies (pure `std`). Respects:
//   - `OCTOX_CPU_ADAMW_SEQUENTIAL=1` : force exact sequential scalar path (diagnostics)
//   - `OCTOX_CPU_ADAMW_THREADS=<N>`  : thread count for shared pool (clamped 1..=64)
//   - `OCTOX_CPU_ADAMW_SIMD=0`       : disable explicit AVX2 kernels (use scalar fallback)
//
// Safety invariants:
//   - `CpuWorkerPool::run_scoped` blocks the calling thread until every worker has
//     finished executing the task closure, so stack-borrowed references stay valid for
//     the entire dispatch lifetime.
//   - `dispatch_lock` serializes concurrent dispatches on the same pool.
//   - All chunks passed to workers come from non-overlapping slices aligned to
//     cache-line-friendly sizes (>= 32 KiB per array) to eliminate false sharing.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Default chunk size (in f32 elements): 32768 * 4 B = 128 KiB per array.
/// Four arrays (p, m, v, g) fit well inside L2 cache per core while exposing
/// enough chunks to balance load across 6-12 threads without over-splitting.
pub(crate) const CPU_OFFLOAD_CHUNK_ELEMS: usize = 32 * 1024;

/// Minimum total elements across a work batch before dispatching to worker threads.
pub(crate) const CPU_OFFLOAD_MIN_PARALLEL_ELEMS: usize = 32 * 1024;

/// Resolves whether sequential scalar mode is forced via `OCTOX_CPU_ADAMW_SEQUENTIAL`.
pub fn cpu_adamw_sequential_env() -> bool {
    static SEQ: OnceLock<bool> = OnceLock::new();
    *SEQ.get_or_init(|| {
        matches!(
            std::env::var("OCTOX_CPU_ADAMW_SEQUENTIAL").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes") | Ok("YES")
        )
    })
}

/// Resolves whether explicit AVX2 SIMD kernels are enabled (`OCTOX_CPU_ADAMW_SIMD`, default true).
pub fn cpu_adamw_simd_enabled() -> bool {
    static SIMD: OnceLock<bool> = OnceLock::new();
    *SIMD.get_or_init(|| {
        !matches!(
            std::env::var("OCTOX_CPU_ADAMW_SIMD").as_deref(),
            Ok("0") | Ok("false") | Ok("FALSE") | Ok("no") | Ok("NO")
        )
    })
}

/// Default worker thread count for CPU AdamW / grad norm.
/// Uses `OCTOX_CPU_ADAMW_THREADS` if set, otherwise defaults to half of logical CPUs
/// (typically physical cores on SMT CPUs) clamped to `[1, 16]`.
pub fn cpu_adamw_default_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        if let Ok(raw) = std::env::var("OCTOX_CPU_ADAMW_THREADS") {
            if let Ok(n) = raw.trim().parse::<usize>() {
                return n.clamp(1, 64);
            }
        }
        let logical = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        if logical >= 8 {
            (logical / 2).clamp(1, 16)
        } else {
            logical.clamp(1, 16)
        }
    })
}

/// Returns the active thread count considering `OCTOX_CPU_ADAMW_SEQUENTIAL`.
pub(crate) fn active_cpu_threads() -> usize {
    if cpu_adamw_sequential_env() {
        1
    } else {
        cpu_adamw_default_threads()
    }
}

struct PoolJob {
    // Type-erased pointer to a stack-local `&dyn (Fn(usize, usize) + Sync)`.
    // Only accessed while workers are signaled during `run_scoped`, which waits
    // for all workers to finish before returning.
    fn_ptr: usize,
    total_threads: usize,
}

struct PoolInner {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

struct PoolState {
    generation: u64,
    shutdown: bool,
    job: Option<PoolJob>,
    remaining: usize,
}

/// Persistent shared thread pool using a barrier-scoped dispatch.
/// Calling thread acts as worker 0, so `num_threads == 1` spawns zero OS threads.
pub(crate) struct CpuWorkerPool {
    num_threads: usize,
    dispatch_lock: Mutex<()>,
    inner: Arc<PoolInner>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl CpuWorkerPool {
    pub(crate) fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.clamp(1, 64);
        let inner = Arc::new(PoolInner {
            state: Mutex::new(PoolState {
                generation: 0,
                shutdown: false,
                job: None,
                remaining: 0,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(num_threads.saturating_sub(1));
        for worker_id in 1..num_threads {
            let inner = Arc::clone(&inner);
            let handle = std::thread::Builder::new()
                .name(format!("octox-cpu-adamw-{worker_id}"))
                .spawn(move || worker_loop(worker_id, inner))
                .expect("failed to spawn CpuAdamW worker thread");
            workers.push(handle);
        }

        Self {
            num_threads,
            dispatch_lock: Mutex::new(()),
            inner,
            workers,
        }
    }

    pub(crate) fn run_scoped<F>(&self, task: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if self.num_threads <= 1 {
            task(0, 1);
            return;
        }

        let _dispatch_guard = self
            .dispatch_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let task_ref: &(dyn Fn(usize, usize) + Sync) = &task;
        // Erase lifetime to a raw pointer word; strictly valid until `remaining == 0` below.
        let fn_ptr = std::ptr::addr_of!(*task_ref) as *const () as usize;

        // Transmute trait object metadata pair onto the stack safely via a boxless holder.
        #[allow(dead_code)]
        struct Erased<'a>(&'a (dyn Fn(usize, usize) + Sync));
        let holder = Erased(task_ref);
        let holder_ptr = std::ptr::addr_of!(holder) as usize;
        let _ = fn_ptr;

        let worker_count = self.num_threads - 1;
        {
            let mut st = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.generation = st.generation.wrapping_add(1);
            st.remaining = worker_count;
            st.job = Some(PoolJob {
                fn_ptr: holder_ptr,
                total_threads: self.num_threads,
            });
            self.inner.work_cv.notify_all();
        }

        // Calling thread executes worker 0.
        let caller_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            task(0, self.num_threads);
        }));

        // Wait for all background workers to complete before `holder` leaves scope.
        let mut st = self
            .inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while st.remaining > 0 {
            st = self
                .inner
                .done_cv
                .wait(st)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        st.job = None;
        drop(st);

        if let Err(payload) = caller_panic {
            std::panic::resume_unwind(payload);
        }
    }
}

impl Drop for CpuWorkerPool {
    fn drop(&mut self) {
        {
            let mut st = self
                .inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.shutdown = true;
            st.generation = st.generation.wrapping_add(1);
            self.inner.work_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(worker_id: usize, inner: Arc<PoolInner>) {
    let mut seen_gen = 0u64;
    loop {
        let (fn_ptr, total_threads, job_gen) = {
            let mut st = inner
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            while !st.shutdown && (st.generation == seen_gen || st.job.is_none()) {
                st = inner
                    .work_cv
                    .wait(st)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            if st.shutdown {
                return;
            }
            let job = st.job.as_ref().expect("checked is_some");
            (job.fn_ptr, job.total_threads, st.generation)
        };
        seen_gen = job_gen;

        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            struct Erased<'a>(&'a (dyn Fn(usize, usize) + Sync));
            let holder = &*(fn_ptr as *const Erased<'_>);
            (holder.0)(worker_id, total_threads);
        }));

        let mut st = inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.remaining -= 1;
        if st.remaining == 0 {
            inner.done_cv.notify_one();
        }
    }
}

/// Returns a cached shared worker pool for the requested thread count.
pub(crate) fn shared_cpu_pool(num_threads: usize) -> Option<Arc<CpuWorkerPool>> {
    let n = num_threads.clamp(1, 64);
    if n <= 1 {
        return None;
    }
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<CpuWorkerPool>>>> = OnceLock::new();
    let map = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Some(Arc::clone(
        guard.entry(n).or_insert_with(|| Arc::new(CpuWorkerPool::new(n))),
    ))
}

/// Wrapper for disjoint raw pointers derived from split mutable slices.
#[derive(Clone, Copy)]
pub(crate) struct SendMutPtr(pub(crate) *mut f32);
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

#[derive(Clone, Copy)]
pub(crate) struct SendConstPtr(pub(crate) *const f32);
unsafe impl Send for SendConstPtr {}
unsafe impl Sync for SendConstPtr {}

#[derive(Clone, Copy)]
pub(crate) struct SendF64Ptr(pub(crate) *mut f64);
unsafe impl Send for SendF64Ptr {}
unsafe impl Sync for SendF64Ptr {}

/// Executes `body(chunk_idx)` for all `chunk_idx in 0..num_chunks` across the
/// shared pool using dynamic work stealing via an atomic index counter.
pub(crate) fn parallel_for_chunks<F>(num_chunks: usize, threads: usize, body: F)
where
    F: Fn(usize) + Sync,
{
    if num_chunks == 0 {
        return;
    }
    if threads <= 1 || num_chunks == 1 {
        for idx in 0..num_chunks {
            body(idx);
        }
        return;
    }
    let pool_threads = threads.min(num_chunks);
    let Some(pool) = shared_cpu_pool(pool_threads) else {
        for idx in 0..num_chunks {
            body(idx);
        }
        return;
    };
    let next = AtomicUsize::new(0);
    let aborted = AtomicBool::new(false);
    pool.run_scoped(|_worker_id, _total| {
        loop {
            if aborted.load(Ordering::Relaxed) {
                break;
            }
            let idx = next.fetch_add(1, Ordering::Relaxed);
            if idx >= num_chunks {
                break;
            }
            body(idx);
        }
    });
}

// ============================================================================
// SIMD (AVX2) + Scalar Kernels
// ============================================================================

#[inline]
pub(crate) fn grad_sq_sum_chunk(grad: &[f32], use_simd: bool) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { grad_sq_sum_avx2(grad) };
        }
    }
    let _ = use_simd;
    grad_sq_sum_scalar_unrolled(grad)
}

#[inline]
fn grad_sq_sum_scalar_unrolled(grad: &[f32]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let chunks = grad.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        let g0 = f64::from(c[0]);
        let g1 = f64::from(c[1]);
        let g2 = f64::from(c[2]);
        let g3 = f64::from(c[3]);
        s0 += g0 * g0;
        s1 += g1 * g1;
        s2 += g2 * g2;
        s3 += g3 * g3;
    }
    let mut tail = 0.0_f64;
    for &g in rem {
        let gf = f64::from(g);
        tail += gf * gf;
    }
    (s0 + s1) + (s2 + s3) + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn grad_sq_sum_avx2(grad: &[f32]) -> f64 {
    use std::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let len = grad.len();
    let mut i = 0usize;
    let ptr = grad.as_ptr();

    while i + 8 <= len {
        let v = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        let hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v));
        acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(lo, lo));
        acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(hi, hi));
        i += 8;
    }

    let sum256 = _mm256_add_pd(acc0, acc1);
    let lo128 = _mm256_castpd256_pd128(sum256);
    let hi128 = _mm256_extractf128_pd::<1>(sum256);
    let sum128 = _mm_add_pd(lo128, hi128);
    let mut buf = [0.0_f64; 2];
    unsafe { _mm_storeu_pd(buf.as_mut_ptr(), sum128) };
    let mut total = buf[0] + buf[1];

    while i < len {
        let gf = f64::from(unsafe { *ptr.add(i) });
        total += gf * gf;
        i += 1;
    }
    total
}

#[inline]
pub(crate) fn scale_grad_chunk(grad: &mut [f32], scale: f32, use_simd: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd && std::arch::is_x86_feature_detected!("avx2") {
            unsafe { scale_grad_avx2(grad, scale) };
            return;
        }
    }
    let _ = use_simd;
    for g in grad.iter_mut() {
        *g *= scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_grad_avx2(grad: &mut [f32], scale: f32) {
    use std::arch::x86_64::*;

    let s = _mm256_set1_ps(scale);
    let len = grad.len();
    let ptr = grad.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        let v = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        unsafe { _mm256_storeu_ps(ptr.add(i), _mm256_mul_ps(v, s)) };
        i += 8;
    }
    while i < len {
        unsafe { *ptr.add(i) *= scale };
        i += 1;
    }
}

#[inline]
pub(crate) fn accumulate_grad_chunk(dst: &mut [f32], src: &[f32], use_simd: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd && std::arch::is_x86_feature_detected!("avx2") {
            unsafe { accumulate_grad_avx2(dst, src) };
            return;
        }
    }
    let _ = use_simd;
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accumulate_grad_avx2(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;

    let len = dst.len();
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let mut i = 0usize;
    while i + 8 <= len {
        let vd = unsafe { _mm256_loadu_ps(d_ptr.add(i)) };
        let vs = unsafe { _mm256_loadu_ps(s_ptr.add(i)) };
        unsafe { _mm256_storeu_ps(d_ptr.add(i), _mm256_add_ps(vd, vs)) };
        i += 8;
    }
    while i < len {
        unsafe { *d_ptr.add(i) += *s_ptr.add(i) };
        i += 1;
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AdamWStepParams {
    pub(crate) beta_1: f32,
    pub(crate) beta_2: f32,
    pub(crate) factor_1: f32,
    pub(crate) factor_2: f32,
    pub(crate) eps: f32,
    pub(crate) bias_corr_1: f32,
    pub(crate) bias_corr_2: f32,
    pub(crate) decay_rate: f64,
    pub(crate) decay_mul: f64,
    pub(crate) lr: f64,
    pub(crate) zero_grad_after: bool,
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn adamw_update_chunk(
    m: &mut [f32],
    v: &mut [f32],
    g: &mut [f32],
    p: &mut [f32],
    params: AdamWStepParams,
    use_simd: bool,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_simd && std::arch::is_x86_feature_detected!("avx2") {
            unsafe { adamw_update_avx2(m, v, g, p, params) };
            return;
        }
    }
    let _ = use_simd;
    adamw_update_scalar(m, v, g, p, params);
}

#[inline]
pub(crate) fn adamw_update_scalar(
    m_slice: &mut [f32],
    v_slice: &mut [f32],
    g_slice: &mut [f32],
    p_slice: &mut [f32],
    sp: AdamWStepParams,
) {
    let len = p_slice.len();
    for i in 0..len {
        let g = g_slice[i];
        let m = sp.beta_1 * m_slice[i] + sp.factor_1 * g;
        let v = sp.beta_2 * v_slice[i] + sp.factor_2 * g * g;
        m_slice[i] = m;
        v_slice[i] = v;

        let m_hat = m / sp.bias_corr_1;
        let v_hat = v / sp.bias_corr_2;
        let raw_delta = m_hat / (v_hat.sqrt() + sp.eps);

        let p = p_slice[i];
        let decayed = if sp.decay_rate == 0.0 {
            p
        } else {
            (f64::from(p) * sp.decay_mul) as f32
        };
        p_slice[i] = decayed - (f64::from(raw_delta) * sp.lr) as f32;
        if sp.zero_grad_after {
            g_slice[i] = 0.0;
        }
    }
}

/// AVX2 8-wide AdamW update matching the exact scalar f32/f64 equations
/// (no FMA contraction, f64 decoupled weight decay and lr multiply).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn adamw_update_avx2(
    m_slice: &mut [f32],
    v_slice: &mut [f32],
    g_slice: &mut [f32],
    p_slice: &mut [f32],
    sp: AdamWStepParams,
) {
    use std::arch::x86_64::*;

    let len = p_slice.len();
    let m_ptr = m_slice.as_mut_ptr();
    let v_ptr = v_slice.as_mut_ptr();
    let g_ptr = g_slice.as_mut_ptr();
    let p_ptr = p_slice.as_mut_ptr();

    let b1 = _mm256_set1_ps(sp.beta_1);
    let b2 = _mm256_set1_ps(sp.beta_2);
    let f1 = _mm256_set1_ps(sp.factor_1);
    let f2 = _mm256_set1_ps(sp.factor_2);
    let eps = _mm256_set1_ps(sp.eps);
    let bc1 = _mm256_set1_ps(sp.bias_corr_1);
    let bc2 = _mm256_set1_ps(sp.bias_corr_2);
    let zero = _mm256_setzero_ps();
    let decay_mul_pd = _mm256_set1_pd(sp.decay_mul);
    let lr_pd = _mm256_set1_pd(sp.lr);
    let has_decay = sp.decay_rate != 0.0;

    let mut i = 0usize;
    while i + 8 <= len {
        let g = unsafe { _mm256_loadu_ps(g_ptr.add(i)) };
        let m_old = unsafe { _mm256_loadu_ps(m_ptr.add(i)) };
        let v_old = unsafe { _mm256_loadu_ps(v_ptr.add(i)) };
        let p = unsafe { _mm256_loadu_ps(p_ptr.add(i)) };

        // m = beta_1 * m + (1 - beta_1) * g
        let m_new = _mm256_add_ps(_mm256_mul_ps(b1, m_old), _mm256_mul_ps(f1, g));
        // v = beta_2 * v + (1 - beta_2) * g * g
        let f2g = _mm256_mul_ps(f2, g);
        let v_new = _mm256_add_ps(_mm256_mul_ps(b2, v_old), _mm256_mul_ps(f2g, g));

        unsafe {
            _mm256_storeu_ps(m_ptr.add(i), m_new);
            _mm256_storeu_ps(v_ptr.add(i), v_new);
            if sp.zero_grad_after {
                _mm256_storeu_ps(g_ptr.add(i), zero);
            }
        }

        // m_hat = m / (1 - beta_1^t)
        let m_hat = _mm256_div_ps(m_new, bc1);
        // v_hat = v / (1 - beta_2^t)
        let v_hat = _mm256_div_ps(v_new, bc2);
        // raw_delta = m_hat / (sqrt(v_hat) + epsilon)
        let raw_delta = _mm256_div_ps(m_hat, _mm256_add_ps(_mm256_sqrt_ps(v_hat), eps));

        // Exact f64 decoupled weight decay & lr multiplication matching scalar code.
        let rd_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(raw_delta));
        let rd_hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(raw_delta));
        let step_lo = _mm256_cvtpd_ps(_mm256_mul_pd(rd_lo, lr_pd));
        let step_hi = _mm256_cvtpd_ps(_mm256_mul_pd(rd_hi, lr_pd));
        let step = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(step_lo), step_hi);

        let decayed = if has_decay {
            let p_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(p));
            let p_hi = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(p));
            let d_lo = _mm256_cvtpd_ps(_mm256_mul_pd(p_lo, decay_mul_pd));
            let d_hi = _mm256_cvtpd_ps(_mm256_mul_pd(p_hi, decay_mul_pd));
            _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(d_lo), d_hi)
        } else {
            p
        };

        let p_new = _mm256_sub_ps(decayed, step);
        unsafe { _mm256_storeu_ps(p_ptr.add(i), p_new) };

        i += 8;
    }

    if i < len {
        adamw_update_scalar(
            &mut m_slice[i..],
            &mut v_slice[i..],
            &mut g_slice[i..],
            &mut p_slice[i..],
            sp,
        );
    }
}
