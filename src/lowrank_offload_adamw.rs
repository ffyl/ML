// CPU-resident AdamW optimizer with gradient accumulation, global norm clipping,
// and residency-independent binary checkpoint serialization.
//
// Matches Burn 0.22.1's `AdamW` update equations:
//   m = beta_1 * m + (1 - beta_1) * g
//   v = beta_2 * v + (1 - beta_2) * g^2
//   m_hat = m / (1 - beta_1^t)
//   v_hat = v / (1 - beta_2^t)
//   raw_delta = m_hat / (sqrt(v_hat) + epsilon)
//   p = p * (1 - lr * weight_decay) - lr * raw_delta

use std::io::{Read, Write};

const CPU_ADAMW_MAGIC: &[u8; 8] = b"OXCA\0\0\0\x01";

#[derive(Clone, Debug)]
pub struct CpuAdamWConfig {
    pub beta_1: f32,
    pub beta_2: f32,
    pub epsilon: f32,
}

impl Default for CpuAdamWConfig {
    fn default() -> Self {
        Self {
            beta_1: 0.9,
            beta_2: 0.95,
            epsilon: 1e-5,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CpuParamState {
    pub name: String,
    pub shape: Vec<usize>,
    pub weight_decay: f32,
    pub time: u64,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub grad: Vec<f32>,
    pub has_grad: bool,
}

impl CpuParamState {
    pub fn new(name: impl Into<String>, shape: Vec<usize>, weight_decay: f32) -> Self {
        let len = shape.iter().product();
        Self {
            name: name.into(),
            shape,
            weight_decay,
            time: 0,
            m: vec![0.0; len],
            v: vec![0.0; len],
            grad: vec![0.0; len],
            has_grad: false,
        }
    }

    pub fn len(&self) -> usize {
        self.m.len()
    }

    pub fn is_empty(&self) -> bool {
        self.m.is_empty()
    }

    pub fn byte_len(&self) -> usize {
        (self.m.len() + self.v.len() + self.grad.len()) * std::mem::size_of::<f32>()
    }
}

/// CPU-resident AdamW optimizer holding momentum, variance, and gradient
/// accumulation buffers entirely in system RAM.
#[derive(Clone, Debug)]
pub struct CpuAdamW {
    pub config: CpuAdamWConfig,
    pub params: Vec<CpuParamState>,
}

impl CpuAdamW {
    pub fn new(config: CpuAdamWConfig) -> Self {
        Self {
            config,
            params: Vec::new(),
        }
    }

    pub fn register_param(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        weight_decay: f32,
    ) -> usize {
        let idx = self.params.len();
        self.params.push(CpuParamState::new(name, shape, weight_decay));
        idx
    }

    pub fn total_bytes(&self) -> usize {
        self.params.iter().map(CpuParamState::byte_len).sum()
    }

    pub fn zero_grad(&mut self) {
        for p in &mut self.params {
            if p.has_grad {
                p.grad.fill(0.0);
                p.has_grad = false;
            }
        }
    }

    /// Accumulates a gradient slice into parameter `idx` (supports gradient accumulation).
    pub fn accumulate_grad(&mut self, idx: usize, values: &[f32]) -> Result<(), OffloadError> {
        let param = self
            .params
            .get_mut(idx)
            .ok_or_else(|| OffloadError::InvalidParameter(format!("unknown param index {idx}")))?;
        if param.grad.len() != values.len() {
            return Err(OffloadError::InvalidParameter(format!(
                "gradient length mismatch for {}: expected {}, got {}",
                param.name,
                param.grad.len(),
                values.len()
            )));
        }
        if !param.has_grad {
            let len = values.len();
            if cpu_adamw_sequential_env() || len < CPU_OFFLOAD_MIN_PARALLEL_ELEMS {
                param.grad.copy_from_slice(values);
            } else {
                let num_chunks = len.div_ceil(CPU_OFFLOAD_CHUNK_ELEMS);
                let dst_ptr = SendMutPtr(param.grad.as_mut_ptr());
                let src_ptr = SendConstPtr(values.as_ptr());
                parallel_for_chunks(num_chunks, active_cpu_threads(), |c_idx| {
                    let start = c_idx * CPU_OFFLOAD_CHUNK_ELEMS;
                    let clen = (len - start).min(CPU_OFFLOAD_CHUNK_ELEMS);
                    let dp = dst_ptr;
                    let sp = src_ptr;
                    unsafe {
                        let d = std::slice::from_raw_parts_mut(dp.0.add(start), clen);
                        let s = std::slice::from_raw_parts(sp.0.add(start), clen);
                        d.copy_from_slice(s);
                    }
                });
            }
            param.has_grad = true;
        } else {
            let len = values.len();
            if cpu_adamw_sequential_env() || len < CPU_OFFLOAD_MIN_PARALLEL_ELEMS {
                for (dst, src) in param.grad.iter_mut().zip(values) {
                    *dst += *src;
                }
            } else {
                let use_simd = cpu_adamw_simd_enabled();
                let num_chunks = len.div_ceil(CPU_OFFLOAD_CHUNK_ELEMS);
                let dst_ptr = SendMutPtr(param.grad.as_mut_ptr());
                let src_ptr = SendConstPtr(values.as_ptr());
                parallel_for_chunks(num_chunks, active_cpu_threads(), |c_idx| {
                    let start = c_idx * CPU_OFFLOAD_CHUNK_ELEMS;
                    let clen = (len - start).min(CPU_OFFLOAD_CHUNK_ELEMS);
                    let dp = dst_ptr;
                    let sp = src_ptr;
                    unsafe {
                        let d = std::slice::from_raw_parts_mut(dp.0.add(start), clen);
                        let s = std::slice::from_raw_parts(sp.0.add(start), clen);
                        accumulate_grad_chunk(d, s, use_simd);
                    }
                });
            }
        }
        Ok(())
    }

    /// Computes global L2 gradient norm across all parameters that received a gradient
    /// using the exact original single-threaded scalar loop (for comparison and diagnostics).
    pub fn global_grad_norm_sequential(&self) -> f64 {
        let mut sq_sum = 0.0_f64;
        for p in &self.params {
            if !p.has_grad {
                continue;
            }
            for &g in &p.grad {
                let gf = f64::from(g);
                sq_sum += gf * gf;
            }
        }
        sq_sum.sqrt()
    }

    /// Computes global L2 gradient norm across all parameters that received a gradient
    /// using the shared thread pool (chunked) and optional AVX2 SIMD with deterministic
    /// f64 reduction order.
    pub fn global_grad_norm_with_threads(&self, threads: usize, use_simd: bool) -> f64 {
        let mut chunks: Vec<(SendConstPtr, usize)> = Vec::new();
        let mut total_elems = 0usize;
        for p in &self.params {
            if !p.has_grad {
                continue;
            }
            total_elems += p.grad.len();
            for c in p.grad.chunks(CPU_OFFLOAD_CHUNK_ELEMS) {
                chunks.push((SendConstPtr(c.as_ptr()), c.len()));
            }
        }
        if chunks.is_empty() {
            return 0.0;
        }
        let eff_threads = if total_elems < CPU_OFFLOAD_MIN_PARALLEL_ELEMS {
            1
        } else {
            threads.max(1)
        };
        let mut partials = vec![0.0_f64; chunks.len()];
        let partials_ptr = SendF64Ptr(partials.as_mut_ptr());
        parallel_for_chunks(chunks.len(), eff_threads, |idx| {
            let (ptr, len) = chunks[idx];
            let slice = unsafe { std::slice::from_raw_parts(ptr.0, len) };
            let sum = grad_sq_sum_chunk(slice, use_simd);
            unsafe {
                let out = partials_ptr;
                *out.0.add(idx) = sum;
            }
        });
        // Deterministic f64 reduction in chunk index order.
        let mut sq_sum = 0.0_f64;
        for s in partials {
            sq_sum += s;
        }
        sq_sum.sqrt()
    }

    /// Computes global L2 gradient norm across all parameters that received a gradient.
    pub fn global_grad_norm(&self) -> f64 {
        if cpu_adamw_sequential_env() {
            self.global_grad_norm_sequential()
        } else {
            self.global_grad_norm_with_threads(active_cpu_threads(), cpu_adamw_simd_enabled())
        }
    }

    /// Clips gradients in-place using the exact sequential scalar path (for diagnostics).
    pub fn clip_global_grad_norm_sequential(
        &mut self,
        max_norm: f32,
    ) -> Result<(f64, f64), OffloadError> {
        if !max_norm.is_finite() || max_norm <= 0.0 {
            return Err(OffloadError::InvalidParameter(
                "gradient clipping max_norm must be finite and positive".to_owned(),
            ));
        }
        let norm_before = self.global_grad_norm_sequential();
        if !norm_before.is_finite() {
            return Ok((norm_before, norm_before));
        }
        let max_norm_f64 = f64::from(max_norm);
        if norm_before > max_norm_f64 && norm_before > 0.0 {
            let scale = (max_norm_f64 / norm_before) as f32;
            for p in &mut self.params {
                if !p.has_grad {
                    continue;
                }
                for g in &mut p.grad {
                    *g *= scale;
                }
            }
            Ok((norm_before, norm_before * f64::from(scale)))
        } else {
            Ok((norm_before, norm_before))
        }
    }

    /// Clips gradients in-place by global L2 norm using the specified thread count and SIMD flag.
    pub fn clip_global_grad_norm_with_threads(
        &mut self,
        max_norm: f32,
        threads: usize,
        use_simd: bool,
    ) -> Result<(f64, f64), OffloadError> {
        if !max_norm.is_finite() || max_norm <= 0.0 {
            return Err(OffloadError::InvalidParameter(
                "gradient clipping max_norm must be finite and positive".to_owned(),
            ));
        }
        let norm_before = self.global_grad_norm_with_threads(threads, use_simd);
        if !norm_before.is_finite() {
            return Ok((norm_before, norm_before));
        }
        let max_norm_f64 = f64::from(max_norm);
        if norm_before > max_norm_f64 && norm_before > 0.0 {
            let scale = (max_norm_f64 / norm_before) as f32;
            let mut chunks: Vec<(SendMutPtr, usize)> = Vec::new();
            let mut total_elems = 0usize;
            for p in &mut self.params {
                if !p.has_grad {
                    continue;
                }
                total_elems += p.grad.len();
                for c in p.grad.chunks_mut(CPU_OFFLOAD_CHUNK_ELEMS) {
                    chunks.push((SendMutPtr(c.as_mut_ptr()), c.len()));
                }
            }
            let eff_threads = if total_elems < CPU_OFFLOAD_MIN_PARALLEL_ELEMS {
                1
            } else {
                threads.max(1)
            };
            parallel_for_chunks(chunks.len(), eff_threads, |idx| {
                let (ptr, len) = chunks[idx];
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr.0, len) };
                scale_grad_chunk(slice, scale, use_simd);
            });
            Ok((norm_before, norm_before * f64::from(scale)))
        } else {
            Ok((norm_before, norm_before))
        }
    }

    /// Clips gradients in-place by global L2 norm. Returns `(norm_before, norm_after)`.
    pub fn clip_global_grad_norm(&mut self, max_norm: f32) -> Result<(f64, f64), OffloadError> {
        if cpu_adamw_sequential_env() {
            self.clip_global_grad_norm_sequential(max_norm)
        } else {
            self.clip_global_grad_norm_with_threads(
                max_norm,
                active_cpu_threads(),
                cpu_adamw_simd_enabled(),
            )
        }
    }

    /// Applies one AdamW step to parameter `idx` using the exact sequential scalar loop.
    pub fn step_param_sequential(
        &mut self,
        idx: usize,
        lr: f64,
        values: &mut [f32],
    ) -> Result<bool, OffloadError> {
        let param = self
            .params
            .get_mut(idx)
            .ok_or_else(|| OffloadError::InvalidParameter(format!("unknown param index {idx}")))?;
        if !param.has_grad {
            return Ok(false);
        }
        if values.len() != param.m.len() {
            return Err(OffloadError::InvalidParameter(format!(
                "parameter length mismatch for {}: expected {}, got {}",
                param.name,
                param.m.len(),
                values.len()
            )));
        }

        let beta_1 = self.config.beta_1;
        let beta_2 = self.config.beta_2;
        let factor_1 = 1.0 - beta_1;
        let factor_2 = 1.0 - beta_2;
        let eps = self.config.epsilon;

        param.time += 1;
        let t = i32::try_from(param.time).unwrap_or(i32::MAX);
        let bias_corr_1 = 1.0 - beta_1.powi(t);
        let bias_corr_2 = 1.0 - beta_2.powi(t);
        let decay_rate = lr * f64::from(param.weight_decay);
        let decay_mul = 1.0 - decay_rate;

        for i in 0..values.len() {
            let g = param.grad[i];
            let m = beta_1 * param.m[i] + factor_1 * g;
            let v = beta_2 * param.v[i] + factor_2 * g * g;
            param.m[i] = m;
            param.v[i] = v;

            let m_hat = m / bias_corr_1;
            let v_hat = v / bias_corr_2;
            let raw_delta = m_hat / (v_hat.sqrt() + eps);

            let p = values[i];
            let decayed = if decay_rate == 0.0 {
                p
            } else {
                (f64::from(p) * decay_mul) as f32
            };
            values[i] = decayed - (f64::from(raw_delta) * lr) as f32;
        }
        Ok(true)
    }

    /// Applies one AdamW step to parameter `idx`, updating `values` in RAM in-place.
    /// Parameters that did not receive a gradient (e.g. inactive MoE experts) are skipped.
    pub fn step_param(
        &mut self,
        idx: usize,
        lr: f64,
        values: &mut [f32],
    ) -> Result<bool, OffloadError> {
        if cpu_adamw_sequential_env() {
            return self.step_param_sequential(idx, lr, values);
        }
        let threads = active_cpu_threads();
        let use_simd = cpu_adamw_simd_enabled();
        let param = self
            .params
            .get_mut(idx)
            .ok_or_else(|| OffloadError::InvalidParameter(format!("unknown param index {idx}")))?;
        if !param.has_grad {
            return Ok(false);
        }
        if values.len() != param.m.len() {
            return Err(OffloadError::InvalidParameter(format!(
                "parameter length mismatch for {}: expected {}, got {}",
                param.name,
                param.m.len(),
                values.len()
            )));
        }

        let beta_1 = self.config.beta_1;
        let beta_2 = self.config.beta_2;
        let factor_1 = 1.0 - beta_1;
        let factor_2 = 1.0 - beta_2;
        let eps = self.config.epsilon;

        param.time += 1;
        let t = i32::try_from(param.time).unwrap_or(i32::MAX);
        let sp = AdamWStepParams {
            beta_1,
            beta_2,
            factor_1,
            factor_2,
            eps,
            bias_corr_1: 1.0 - beta_1.powi(t),
            bias_corr_2: 1.0 - beta_2.powi(t),
            decay_rate: lr * f64::from(param.weight_decay),
            decay_mul: 1.0 - lr * f64::from(param.weight_decay),
            lr,
            zero_grad_after: false,
        };

        let len = values.len();
        if threads <= 1 || len < CPU_OFFLOAD_MIN_PARALLEL_ELEMS {
            adamw_update_chunk(&mut param.m, &mut param.v, &mut param.grad, values, sp, use_simd);
            return Ok(true);
        }

        let num_chunks = len.div_ceil(CPU_OFFLOAD_CHUNK_ELEMS);
        let m_ptr = SendMutPtr(param.m.as_mut_ptr());
        let v_ptr = SendMutPtr(param.v.as_mut_ptr());
        let g_ptr = SendMutPtr(param.grad.as_mut_ptr());
        let p_ptr = SendMutPtr(values.as_mut_ptr());
        parallel_for_chunks(num_chunks, threads, |c_idx| {
            let start = c_idx * CPU_OFFLOAD_CHUNK_ELEMS;
            let clen = (len - start).min(CPU_OFFLOAD_CHUNK_ELEMS);
            let mp = m_ptr;
            let vp = v_ptr;
            let gp = g_ptr;
            let pp = p_ptr;
            unsafe {
                let m = std::slice::from_raw_parts_mut(mp.0.add(start), clen);
                let v = std::slice::from_raw_parts_mut(vp.0.add(start), clen);
                let g = std::slice::from_raw_parts_mut(gp.0.add(start), clen);
                let p = std::slice::from_raw_parts_mut(pp.0.add(start), clen);
                adamw_update_chunk(m, v, g, p, sp, use_simd);
            }
        });
        Ok(true)
    }

    /// Applies one AdamW step across a batch of disjoint parameters using the exact
    /// sequential scalar loop. Optionally clears gradients right after updating each param.
    pub fn step_params_batch_sequential(
        &mut self,
        updates: &mut [(usize, &mut [f32])],
        lr: f64,
        zero_grad_after: bool,
    ) -> Result<(), OffloadError> {
        for (idx, values) in updates.iter_mut() {
            self.step_param_sequential(*idx, lr, values)?;
            if zero_grad_after {
                let p = &mut self.params[*idx];
                if p.has_grad {
                    p.grad.fill(0.0);
                    p.has_grad = false;
                }
            }
        }
        Ok(())
    }

    /// Applies one AdamW step across a batch of disjoint parameters in a single dispatch
    /// on the shared thread pool, splitting large parameters into cache-friendly chunks.
    ///
    /// Returns an error if any index is invalid, repeated, or has a mismatched length.
    /// When `zero_grad_after` is true, gradients are zeroed inside the same cache-hot pass.
    pub fn step_params_batch_with_threads(
        &mut self,
        updates: &mut [(usize, &mut [f32])],
        lr: f64,
        zero_grad_after: bool,
        threads: usize,
        use_simd: bool,
    ) -> Result<(), OffloadError> {
        if updates.is_empty() {
            return Ok(());
        }

        // Validate indices, uniqueness, and lengths before mutating any state or launching workers.
        let mut seen = vec![false; self.params.len()];
        for (idx, values) in updates.iter() {
            let param = self.params.get(*idx).ok_or_else(|| {
                OffloadError::InvalidParameter(format!("unknown param index {idx}"))
            })?;
            if seen[*idx] {
                return Err(OffloadError::InvalidParameter(format!(
                    "duplicate param index {idx} in step_params_batch"
                )));
            }
            seen[*idx] = true;
            if values.len() != param.m.len() {
                return Err(OffloadError::InvalidParameter(format!(
                    "parameter length mismatch for {}: expected {}, got {}",
                    param.name,
                    param.m.len(),
                    values.len()
                )));
            }
        }

        let beta_1 = self.config.beta_1;
        let beta_2 = self.config.beta_2;
        let factor_1 = 1.0 - beta_1;
        let factor_2 = 1.0 - beta_2;
        let eps = self.config.epsilon;

        struct AdamWChunkTask {
            m_ptr: SendMutPtr,
            v_ptr: SendMutPtr,
            g_ptr: SendMutPtr,
            p_ptr: SendMutPtr,
            len: usize,
            sp: AdamWStepParams,
        }

        let mut tasks: Vec<AdamWChunkTask> = Vec::with_capacity(updates.len() * 4);
        let mut total_elems = 0usize;
        let mut updated_indices: Vec<usize> = Vec::with_capacity(updates.len());

        // Advance `param.time` exactly once per parameter with `has_grad`, matching sequential order.
        for (idx, values) in updates.iter_mut() {
            let param = &mut self.params[*idx];
            if !param.has_grad {
                continue;
            }
            param.time += 1;
            let t = i32::try_from(param.time).unwrap_or(i32::MAX);
            let decay_rate = lr * f64::from(param.weight_decay);
            let sp = AdamWStepParams {
                beta_1,
                beta_2,
                factor_1,
                factor_2,
                eps,
                bias_corr_1: 1.0 - beta_1.powi(t),
                bias_corr_2: 1.0 - beta_2.powi(t),
                decay_rate,
                decay_mul: 1.0 - decay_rate,
                lr,
                zero_grad_after,
            };

            let len = values.len();
            total_elems += len;
            updated_indices.push(*idx);

            let m_base = param.m.as_mut_ptr();
            let v_base = param.v.as_mut_ptr();
            let g_base = param.grad.as_mut_ptr();
            let p_base = values.as_mut_ptr();

            let mut offset = 0usize;
            while offset < len {
                let clen = (len - offset).min(CPU_OFFLOAD_CHUNK_ELEMS);
                unsafe {
                    tasks.push(AdamWChunkTask {
                        m_ptr: SendMutPtr(m_base.add(offset)),
                        v_ptr: SendMutPtr(v_base.add(offset)),
                        g_ptr: SendMutPtr(g_base.add(offset)),
                        p_ptr: SendMutPtr(p_base.add(offset)),
                        len: clen,
                        sp,
                    });
                }
                offset += clen;
            }
        }

        if tasks.is_empty() {
            return Ok(());
        }

        let eff_threads = if total_elems < CPU_OFFLOAD_MIN_PARALLEL_ELEMS {
            1
        } else {
            threads.max(1)
        };

        parallel_for_chunks(tasks.len(), eff_threads, |t_idx| {
            let task = &tasks[t_idx];
            unsafe {
                let m = std::slice::from_raw_parts_mut(task.m_ptr.0, task.len);
                let v = std::slice::from_raw_parts_mut(task.v_ptr.0, task.len);
                let g = std::slice::from_raw_parts_mut(task.g_ptr.0, task.len);
                let p = std::slice::from_raw_parts_mut(task.p_ptr.0, task.len);
                adamw_update_chunk(m, v, g, p, task.sp, use_simd);
            }
        });

        if zero_grad_after {
            for idx in updated_indices {
                self.params[idx].has_grad = false;
            }
        }
        Ok(())
    }

    /// Applies one AdamW step across a batch of disjoint parameters using the configured
    /// execution mode (sequential fallback or shared thread pool + SIMD).
    pub fn step_params_batch(
        &mut self,
        updates: &mut [(usize, &mut [f32])],
        lr: f64,
        zero_grad_after: bool,
    ) -> Result<(), OffloadError> {
        if cpu_adamw_sequential_env() {
            self.step_params_batch_sequential(updates, lr, zero_grad_after)
        } else {
            self.step_params_batch_with_threads(
                updates,
                lr,
                zero_grad_after,
                active_cpu_threads(),
                cpu_adamw_simd_enabled(),
            )
        }
    }

    pub fn save_to_writer(&self, w: &mut impl Write) -> std::io::Result<()> {
        w.write_all(CPU_ADAMW_MAGIC)?;
        w.write_all(&self.config.beta_1.to_le_bytes())?;
        w.write_all(&self.config.beta_2.to_le_bytes())?;
        w.write_all(&self.config.epsilon.to_le_bytes())?;
        w.write_all(&(self.params.len() as u64).to_le_bytes())?;
        for p in &self.params {
            let name_bytes = p.name.as_bytes();
            w.write_all(&(name_bytes.len() as u32).to_le_bytes())?;
            w.write_all(name_bytes)?;
            w.write_all(&(p.shape.len() as u32).to_le_bytes())?;
            for &dim in &p.shape {
                w.write_all(&(dim as u64).to_le_bytes())?;
            }
            w.write_all(&p.weight_decay.to_le_bytes())?;
            w.write_all(&p.time.to_le_bytes())?;
            w.write_all(&(p.m.len() as u64).to_le_bytes())?;
            write_f32_slice(w, &p.m)?;
            write_f32_slice(w, &p.v)?;
        }
        Ok(())
    }

    pub fn load_from_reader(r: &mut impl Read) -> Result<Self, OffloadError> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CPU_ADAMW_MAGIC {
            return Err(OffloadError::Checkpoint(
                "invalid CPU AdamW checkpoint magic header".to_owned(),
            ));
        }
        let beta_1 = read_f32(r)?;
        let beta_2 = read_f32(r)?;
        let epsilon = read_f32(r)?;
        let param_count = read_u64(r)? as usize;
        let mut params = Vec::with_capacity(param_count);
        for _ in 0..param_count {
            let name_len = read_u32(r)? as usize;
            let mut name_buf = vec![0u8; name_len];
            r.read_exact(&mut name_buf)?;
            let name = String::from_utf8(name_buf).map_err(|e| {
                OffloadError::Checkpoint(format!("invalid UTF-8 parameter name: {e}"))
            })?;
            let rank = read_u32(r)? as usize;
            let mut shape = Vec::with_capacity(rank);
            for _ in 0..rank {
                shape.push(read_u64(r)? as usize);
            }
            let weight_decay = read_f32(r)?;
            let time = read_u64(r)?;
            let len = read_u64(r)? as usize;
            let expected: usize = shape.iter().product();
            if len != expected {
                return Err(OffloadError::Checkpoint(format!(
                    "CPU AdamW state length mismatch for {name}: expected {expected}, got {len}"
                )));
            }
            let m = read_f32_vec(r, len)?;
            let v = read_f32_vec(r, len)?;
            params.push(CpuParamState {
                name,
                shape,
                weight_decay,
                time,
                m,
                v,
                grad: vec![0.0; len],
                has_grad: false,
            });
        }
        Ok(Self {
            config: CpuAdamWConfig {
                beta_1,
                beta_2,
                epsilon,
            },
            params,
        })
    }

    pub fn save_file(&self, path: impl AsRef<std::path::Path>) -> Result<(), OffloadError> {
        let file = std::fs::File::create(path)?;
        let mut writer = std::io::BufWriter::new(file);
        self.save_to_writer(&mut writer)?;
        writer.flush()?;
        Ok(())
    }

    pub fn load_file(path: impl AsRef<std::path::Path>) -> Result<Self, OffloadError> {
        let file = std::fs::File::open(path)?;
        let mut reader = std::io::BufReader::new(file);
        Self::load_from_reader(&mut reader)
    }
}

pub(crate) fn write_f32_slice(w: &mut impl Write, values: &[f32]) -> std::io::Result<()> {
    // Write in chunks to avoid huge temporary allocations while keeping little-endian order.
    const CHUNK: usize = 16 * 1024;
    let mut buf = Vec::with_capacity(CHUNK.min(values.len()) * 4);
    for chunk in values.chunks(CHUNK) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf)?;
    }
    Ok(())
}

pub(crate) fn read_f32_vec(r: &mut impl Read, len: usize) -> std::io::Result<Vec<f32>> {
    const CHUNK: usize = 16 * 1024;
    let mut out = Vec::with_capacity(len);
    let mut buf = vec![0u8; CHUNK.min(len) * 4];
    let mut remaining = len;
    while remaining > 0 {
        let take = remaining.min(CHUNK);
        let byte_slice = &mut buf[..take * 4];
        r.read_exact(byte_slice)?;
        for bytes in byte_slice.chunks_exact(4) {
            out.push(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }
        remaining -= take;
    }
    Ok(out)
}

pub(crate) fn read_f32(r: &mut impl Read) -> std::io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

pub(crate) fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

pub(crate) fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
