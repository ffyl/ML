//! CPU-side backing store and deterministic VRAM residency planner for LowRank factors.
//!
//! This module owns host copies and residency metadata only. It does not perform CUDA
//! transfers or participate in autograd; the trainer must connect those operations to
//! the forward/backward lifecycle before training offload can be enabled.

use std::collections::HashMap;

/// Stable identifier assigned to one LowRank factor (A or B).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FactorId(pub u64);

/// A row-major FP32 factor stored in CPU memory.
#[derive(Clone, Debug, PartialEq)]
pub struct HostFactor {
    rows: usize,
    cols: usize,
    values: Vec<f32>,
}

impl HostFactor {
    pub fn new(rows: usize, cols: usize, values: Vec<f32>) -> Result<Self, ResidencyError> {
        if rows == 0 || cols == 0 {
            return Err(ResidencyError::InvalidShape);
        }
        let expected = rows.checked_mul(cols).ok_or(ResidencyError::SizeOverflow)?;
        if values.len() != expected {
            return Err(ResidencyError::ValueCountMismatch { expected, actual: values.len() });
        }
        Ok(Self { rows, cols, values })
    }

    pub fn shape(&self) -> [usize; 2] { [self.rows, self.cols] }
    pub fn values(&self) -> &[f32] { &self.values }
    pub fn values_mut(&mut self) -> &mut [f32] { &mut self.values }
    pub fn byte_len(&self) -> usize { self.values.len() * std::mem::size_of::<f32>() }
}

#[derive(Clone, Copy, Debug)]
struct ResidentEntry { bytes: usize, last_used: u64, pinned: bool }

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResidencyError {
    InvalidShape,
    SizeOverflow,
    ValueCountMismatch { expected: usize, actual: usize },
    DuplicateFactor(FactorId),
    MissingFactor(FactorId),
    FactorExceedsBudget { factor_bytes: usize, budget_bytes: usize },
    PinnedFactorsExceedBudget { required_bytes: usize, budget_bytes: usize },
}

impl std::fmt::Display for ResidencyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidShape => write!(f, "factor dimensions must be positive"),
            Self::SizeOverflow => write!(f, "factor size overflowed usize"),
            Self::ValueCountMismatch { expected, actual } => write!(f, "factor has {actual} values, expected {expected}"),
            Self::DuplicateFactor(id) => write!(f, "factor {:?} already exists", id),
            Self::MissingFactor(id) => write!(f, "factor {:?} does not exist", id),
            Self::FactorExceedsBudget { factor_bytes, budget_bytes } => write!(f, "factor requires {factor_bytes} bytes, exceeding VRAM budget {budget_bytes}"),
            Self::PinnedFactorsExceedBudget { required_bytes, budget_bytes } => write!(f, "pinned factors require {required_bytes} bytes, exceeding VRAM budget {budget_bytes}"),
        }
    }
}
impl std::error::Error for ResidencyError {}

/// CPU master copies plus an LRU planner for a bounded GPU working set.
///
/// Host factors remain available when marked non-resident. admit() returns IDs
/// that the caller must evict from VRAM before uploading the requested factor.
/// This type updates metadata only; it never claims that a CUDA transfer occurred.
#[derive(Debug)]
pub struct LowRankResidencyManager {
    budget_bytes: usize,
    resident_bytes: usize,
    clock: u64,
    host: HashMap<FactorId, HostFactor>,
    resident: HashMap<FactorId, ResidentEntry>,
}

impl LowRankResidencyManager {
    pub fn new(budget_bytes: usize) -> Self {
        Self { budget_bytes, resident_bytes: 0, clock: 0, host: HashMap::new(), resident: HashMap::new() }
    }

    pub fn insert_host(&mut self, id: FactorId, factor: HostFactor) -> Result<(), ResidencyError> {
        if self.host.contains_key(&id) { return Err(ResidencyError::DuplicateFactor(id)); }
        self.host.insert(id, factor);
        Ok(())
    }

    pub fn host_factor(&self, id: FactorId) -> Result<&HostFactor, ResidencyError> {
        self.host.get(&id).ok_or(ResidencyError::MissingFactor(id))
    }

    pub fn host_factor_mut(&mut self, id: FactorId) -> Result<&mut HostFactor, ResidencyError> {
        self.host.get_mut(&id).ok_or(ResidencyError::MissingFactor(id))
    }

    pub fn factor_ids(&self) -> Vec<FactorId> {
        let mut ids: Vec<FactorId> = self.host.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    pub fn resident_ids(&self) -> Vec<FactorId> {
        let mut ids: Vec<FactorId> = self.resident.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    pub fn remove_host(&mut self, id: FactorId) -> Result<HostFactor, ResidencyError> {
        if self.resident.contains_key(&id) { self.release(id)?; }
        self.host.remove(&id).ok_or(ResidencyError::MissingFactor(id))
    }

    /// Admit a factor and return least-recently-used victims. Pinned entries cannot
    /// be selected. The caller is responsible for actual device copies and autograd safety.
    pub fn admit(&mut self, id: FactorId) -> Result<Vec<FactorId>, ResidencyError> {
        let factor_bytes = self.host_factor(id)?.byte_len();
        if factor_bytes > self.budget_bytes {
            return Err(ResidencyError::FactorExceedsBudget { factor_bytes, budget_bytes: self.budget_bytes });
        }
        self.tick();
        if let Some(entry) = self.resident.get_mut(&id) {
            entry.last_used = self.clock;
            return Ok(Vec::new());
        }

        let pinned_bytes = self.resident.values().filter(|entry| entry.pinned).map(|entry| entry.bytes).sum::<usize>();
        if pinned_bytes + factor_bytes > self.budget_bytes {
            return Err(ResidencyError::PinnedFactorsExceedBudget { required_bytes: pinned_bytes + factor_bytes, budget_bytes: self.budget_bytes });
        }

        let mut victims = Vec::new();
        while self.resident_bytes + factor_bytes > self.budget_bytes {
            let victim = self.resident.iter()
                .filter(|(_, entry)| !entry.pinned)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(victim, _)| *victim)
                .ok_or(ResidencyError::PinnedFactorsExceedBudget {
                    required_bytes: self.resident_bytes + factor_bytes,
                    budget_bytes: self.budget_bytes,
                })?;
            let entry = self.resident.remove(&victim).expect("selected resident factor");
            self.resident_bytes -= entry.bytes;
            victims.push(victim);
        }
        self.resident.insert(id, ResidentEntry { bytes: factor_bytes, last_used: self.clock, pinned: false });
        self.resident_bytes += factor_bytes;
        Ok(victims)
    }

    pub fn touch(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        self.tick();
        let entry = self.resident.get_mut(&id).ok_or(ResidencyError::MissingFactor(id))?;
        entry.last_used = self.clock;
        Ok(())
    }

    pub fn pin(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        self.touch(id)?;
        self.resident.get_mut(&id).expect("touched resident factor").pinned = true;
        Ok(())
    }

    pub fn unpin(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        let entry = self.resident.get_mut(&id).ok_or(ResidencyError::MissingFactor(id))?;
        entry.pinned = false;
        Ok(())
    }

    pub fn release(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        let entry = self.resident.remove(&id).ok_or(ResidencyError::MissingFactor(id))?;
        self.resident_bytes -= entry.bytes;
        Ok(())
    }

    pub fn is_resident(&self, id: FactorId) -> bool { self.resident.contains_key(&id) }
    pub fn is_pinned(&self, id: FactorId) -> bool { self.resident.get(&id).is_some_and(|entry| entry.pinned) }
    pub fn resident_count(&self) -> usize { self.resident.len() }
    pub fn pinned_count(&self) -> usize { self.resident.values().filter(|entry| entry.pinned).count() }
    pub fn budget_bytes(&self) -> usize { self.budget_bytes }
    pub fn resident_bytes(&self) -> usize { self.resident_bytes }
    pub fn host_bytes(&self) -> usize { self.host.values().map(HostFactor::byte_len).sum() }

    fn tick(&mut self) { self.clock = self.clock.wrapping_add(1); }
}

include!("lowrank_offload_cuda.rs");
include!("lowrank_offload_adamw.rs");
include!("lowrank_offload_runtime.rs");

#[cfg(test)]
mod tests {
    use super::*;
    use burn::{
        module::Module,
        prelude::*,
        tensor::{Int, TensorData},
    };
    use crate::models::transformer::OctonionTransformerConfig;

    fn factor(elements: usize) -> HostFactor { HostFactor::new(1, elements, vec![0.0; elements]).unwrap() }

    #[test]
    fn stores_factor_in_host_memory_and_tracks_size() {
        let mut manager = LowRankResidencyManager::new(16);
        manager.insert_host(FactorId(1), factor(8)).unwrap();
        assert_eq!(manager.host_factor(FactorId(1)).unwrap().shape(), [1, 8]);
        assert_eq!(manager.host_bytes(), 32);
        assert_eq!(manager.resident_bytes(), 0);
    }

    #[test]
    fn admission_evicts_least_recently_used_factor() {
        let mut manager = LowRankResidencyManager::new(32);
        for id in 1..=3 { manager.insert_host(FactorId(id), factor(4)).unwrap(); }
        assert!(manager.admit(FactorId(1)).unwrap().is_empty());
        assert!(manager.admit(FactorId(2)).unwrap().is_empty());
        manager.touch(FactorId(1)).unwrap();
        assert_eq!(manager.admit(FactorId(3)).unwrap(), vec![FactorId(2)]);
        assert!(manager.is_resident(FactorId(1)));
        assert!(!manager.is_resident(FactorId(2)));
        assert!(manager.is_resident(FactorId(3)));
        assert_eq!(manager.resident_bytes(), 32);
    }

    #[test]
    fn pinned_factor_is_not_evicted() {
        let mut manager = LowRankResidencyManager::new(32);
        for id in 1..=3 { manager.insert_host(FactorId(id), factor(4)).unwrap(); }
        manager.admit(FactorId(1)).unwrap();
        manager.pin(FactorId(1)).unwrap();
        manager.admit(FactorId(2)).unwrap();
        assert_eq!(manager.admit(FactorId(3)).unwrap(), vec![FactorId(2)]);
        assert!(manager.is_resident(FactorId(1)));
    }

    #[test]
    fn rejects_factor_larger_than_budget_without_mutating_state() {
        let mut manager = LowRankResidencyManager::new(8);
        manager.insert_host(FactorId(1), factor(4)).unwrap();
        assert!(matches!(manager.admit(FactorId(1)), Err(ResidencyError::FactorExceedsBudget { .. })));
        assert_eq!(manager.resident_bytes(), 0);
    }

    #[test]
    fn refuses_admission_when_pinned_set_leaves_insufficient_space() {
        let mut manager = LowRankResidencyManager::new(32);
        for id in 1..=3 { manager.insert_host(FactorId(id), factor(4)).unwrap(); }
        manager.admit(FactorId(1)).unwrap();
        manager.pin(FactorId(1)).unwrap();
        manager.admit(FactorId(2)).unwrap();
        manager.pin(FactorId(2)).unwrap();
        assert!(matches!(manager.admit(FactorId(3)), Err(ResidencyError::PinnedFactorsExceedBudget { .. })));
        assert_eq!(manager.resident_bytes(), 32);
    }

    #[test]
    fn validates_factor_shape_and_value_count() {
        assert!(HostFactor::new(0, 1, vec![]).is_err());
        assert!(HostFactor::new(2, 2, vec![0.0; 3]).is_err());
    }

    #[test]
    fn cpu_adamw_matches_burn_adamw_and_roundtrips_checkpoint() {
        let _guard = cuda_test_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        let initial = vec![0.5_f32, -1.2, 0.3, 2.0, -0.4, 0.7];
        let grads_seq = vec![
            vec![0.1_f32, -0.2, 0.05, 0.4, -0.3, 0.15],
            vec![-0.2_f32, 0.3, 0.1, -0.1, 0.25, -0.05],
            vec![0.05_f32, 0.1, -0.4, 0.2, -0.15, 0.3],
        ];
        let lr = 0.01_f64;
        let wd = 0.1_f32;
        let beta_2 = 0.95_f32;

        // Burn AdamW reference
        use burn::optim::{AdamWConfig, Optimizer};
        let burn_opt = AdamWConfig::new()
            .with_beta_1(0.9)
            .with_beta_2(beta_2)
            .with_epsilon(1e-5)
            .with_weight_decay(wd)
            .build();
        let mut p_burn = Tensor::<1>::from_data(TensorData::new(initial.clone(), [6]), &device);
        let mut s_burn = None;
        for g in &grads_seq {
            let gt = Tensor::<1>::from_data(TensorData::new(g.clone(), [6]), &device);
            let (np, ns) = burn_opt.step(lr, p_burn, gt, s_burn);
            p_burn = np;
            s_burn = ns;
        }
        let expected = read_tensor_vec(p_burn).unwrap();

        // CpuAdamW
        let mut cpu_opt = CpuAdamW::new(CpuAdamWConfig {
            beta_1: 0.9,
            beta_2,
            epsilon: 1e-5,
        });
        let idx = cpu_opt.register_param("w", vec![6], wd);
        let mut p_cpu = initial.clone();
        for g in &grads_seq {
            cpu_opt.zero_grad();
            cpu_opt.accumulate_grad(idx, g).unwrap();
            cpu_opt.step_param(idx, lr, &mut p_cpu).unwrap();
        }
        assert_close(&p_cpu, &expected, 1e-5);

        // Save / load optimizer state and verify step 4 matches uninterrupted
        let mut bytes = Vec::new();
        cpu_opt.save_to_writer(&mut bytes).unwrap();
        let mut restored = CpuAdamW::load_from_reader(&mut bytes.as_slice()).unwrap();
        let g4 = vec![0.12_f32, -0.07, 0.22, -0.18, 0.09, 0.04];
        let mut p_unint = p_cpu.clone();
        let mut p_rest = p_cpu.clone();
        cpu_opt.zero_grad();
        cpu_opt.accumulate_grad(idx, &g4).unwrap();
        cpu_opt.step_param(idx, lr, &mut p_unint).unwrap();
        restored.zero_grad();
        restored.accumulate_grad(idx, &g4).unwrap();
        restored.step_param(idx, lr, &mut p_rest).unwrap();
        assert_close(&p_unint, &p_rest, 0.0);
    }

    #[test]
    fn cpu_adamw_converges_and_clips_global_norm() {
        let mut opt = CpuAdamW::new(CpuAdamWConfig::default());
        let idx = opt.register_param("w", vec![4], 0.01);
        let mut w = vec![3.0_f32, -4.0, 2.0, -1.0];
        let target = vec![0.5_f32, 0.5, -0.5, 0.5];
        for _ in 0..200 {
            let g: Vec<f32> = w.iter().zip(&target).map(|(wi, ti)| 2.0 * (wi - ti)).collect();
            opt.zero_grad();
            opt.accumulate_grad(idx, &g).unwrap();
            let (before, after) = opt.clip_global_grad_norm(1.0).unwrap();
            assert!(after <= before + 1e-6);
            assert!(after <= 1.0 + 1e-5);
            opt.step_param(idx, 0.05, &mut w).unwrap();
        }
        assert_close(&w, &target, 0.05);
    }

    #[test]
    fn gpu_factor_cache_enforces_budget_lru_and_invalidation() {
        let _guard = cuda_test_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        // Budget for exactly 2 factors of 4 f32s (16 bytes each -> 32 bytes total).
        let mut cache = GpuFactorCache::new(32);
        cache.insert_host(FactorId(1), HostFactor::new(2, 2, vec![1.0; 4]).unwrap()).unwrap();
        cache.insert_host(FactorId(2), HostFactor::new(2, 2, vec![2.0; 4]).unwrap()).unwrap();
        cache.insert_host(FactorId(3), HostFactor::new(2, 2, vec![3.0; 4]).unwrap()).unwrap();

        let _t1 = cache.admit_and_pin(FactorId(1), &device).unwrap();
        cache.unpin(FactorId(1)).unwrap();
        let _t2 = cache.admit_and_pin(FactorId(2), &device).unwrap();
        cache.unpin(FactorId(2)).unwrap();
        assert_eq!(cache.resident_tensor_count(), 2);
        assert_eq!(cache.resident_bytes(), 32);

        // Touch factor 1 so factor 2 becomes LRU victim.
        let _t1b = cache.admit_and_pin(FactorId(1), &device).unwrap();
        cache.unpin(FactorId(1)).unwrap();
        let t3 = cache.admit_and_pin(FactorId(3), &device).unwrap();
        cache.unpin(FactorId(3)).unwrap();
        assert_eq!(cache.stats.evictions, 1);
        assert_eq!(cache.stats.cache_hits, 1);
        assert!(cache.residency.is_resident(FactorId(1)));
        assert!(!cache.residency.is_resident(FactorId(2)));
        assert!(cache.residency.is_resident(FactorId(3)));
        assert_close(&read_tensor_vec(t3).unwrap(), &[3.0; 4], 0.0);

        // Modify host factor 3 and invalidate cache: reload must reflect updated RAM weights.
        cache.residency.host_factor_mut(FactorId(3)).unwrap().values_mut().fill(9.0);
        cache.invalidate_all();
        assert_eq!(cache.resident_tensor_count(), 0);
        let t3_new = cache.admit_and_pin(FactorId(3), &device).unwrap();
        cache.unpin(FactorId(3)).unwrap();
        assert_close(&read_tensor_vec(t3_new).unwrap(), &[9.0; 4], 0.0);
    }

    #[test]
    fn offloaded_lowrank_matches_standard_lowrank_forward_backward_and_steps() {
        let _guard = cuda_test_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        use crate::models::transformer::{MatrixKernel, OctonionTransformer};
        use burn::optim::{AdamWConfig, GradientsParams};

        for tie_weights in [false, true] {
            let device = Device::cuda(0).autodiff();
            device.seed(4242 + u64::from(tie_weights));
            let config = OctonionTransformerConfig {
                vocab_size: 32,
                d_model: 16,
                n_heads: 2,
                seq_len: 8,
                d_ff: 64,
                n_layers: 3, // > 1 layer so VRAM budget forces eviction across blocks
                pad_token_id: 0,
                tie_weights,
                moe_enabled: false,
                moe_experts: 4,
                moe_start_layer: 0,
            };
            let rank = 4;

            let mut ref_model =
                OctonionTransformer::new_with_matrix_kernel(config.clone(), &device, MatrixKernel::LowRank, rank)
                    .unwrap()
                    .train();
            let mut ref_opt = AdamWConfig::new()
                .with_beta_1(0.9)
                .with_beta_2(0.95)
                .with_epsilon(1e-5)
                .with_weight_decay(0.1)
                .init();

            // Strictly cap VRAM budget at exactly ONE block's worth of LowRank factors.
            let total_bytes = total_lowrank_factor_bytes(&config, rank);
            let one_block_bytes = min_block_vram_budget_bytes(&config, rank);
            assert!(one_block_bytes < total_bytes);

            let (mut off_model, mut off_opt) = OffloadedLowRankModel::from_transformer(
                ref_model.clone(),
                config.clone(),
                rank,
                one_block_bytes,
                0.95,
                0.1,
                false,
            )
            .unwrap();

            for step in 0..3 {
                let tok_vals: Vec<i32> = (0..16).map(|i| ((i + step * 5) % 31 + 1) as i32).collect();
                let batch = Tensor::<2, Int>::from_data(TensorData::new(tok_vals, [2, 8]), &device);

                // Standard GPU LowRank step
                let ref_logits = ref_model.forward(batch.clone()).unwrap();
                let ref_loss_t = ref_model.next_token_loss(ref_logits, batch.clone()).unwrap();
                let ref_loss_val = read_scalar_f32(ref_loss_t.clone().detach()).unwrap();
                let ref_grads = ref_loss_t.backward();
                let ref_gp = GradientsParams::from_grads(ref_grads, &ref_model);
                ref_model = ref_opt.step(0.01, ref_model, ref_gp);

                // Offloaded CPU LowRank step
                off_opt.zero_grad();
                let out = off_model
                    .forward_backward_step(batch, &device, &mut off_opt)
                    .unwrap();
                assert_eq!(out.missing_grads, 0, "tie_weights={tie_weights} step={step}");
                assert!(
                    (ref_loss_val - out.loss_value).abs() < 1e-4,
                    "tie_weights={tie_weights} step={step}: ref={ref_loss_val} off={}",
                    out.loss_value
                );
                eprintln!(
                    "parity tie_weights={tie_weights} step={step}: ref={ref_loss_val:.7} off={:.7} diff={:.2e}",
                    out.loss_value,
                    (ref_loss_val - out.loss_value).abs()
                );
                off_model.apply_optimizer_step(&mut off_opt, 0.01).unwrap();

                // Verify VRAM budget was never exceeded and evictions actually happened.
                assert!(
                    off_model.factors.stats.peak_resident_bytes <= one_block_bytes,
                    "peak {} exceeded budget {}",
                    off_model.factors.stats.peak_resident_bytes,
                    one_block_bytes
                );
                assert!(off_model.factors.stats.evictions > 0);
            }

            // Eval forward must also match after 3 optimizer updates.
            let probe_vals: Vec<i32> = (0..16).map(|i| (i % 31 + 1) as i32).collect();
            let probe = Tensor::<2, Int>::from_data(TensorData::new(probe_vals.clone(), [2, 8]), &device);
            let ref_eval = ref_model.valid().forward(probe.clone()).unwrap();
            let off_eval = off_model.forward_eval(probe, &device).unwrap();
            let ref_loss_final = read_scalar_f32(
                ref_model
                    .valid()
                    .next_token_loss(
                        ref_eval,
                        Tensor::<2, Int>::from_data(TensorData::new(probe_vals.clone(), [2, 8]), &device),
                    )
                    .unwrap(),
            )
            .unwrap();
            let off_loss_final = read_scalar_f32(
                off_model
                    .next_token_loss(
                        off_eval,
                        Tensor::<2, Int>::from_data(TensorData::new(probe_vals, [2, 8]), &device),
                        &device,
                    )
                    .unwrap(),
            )
            .unwrap();
            eprintln!(
                "parity eval tie_weights={tie_weights}: ref={ref_loss_final:.7} off={off_loss_final:.7} diff={:.2e}",
                (ref_loss_final - off_loss_final).abs()
            );
            assert!(
                (ref_loss_final - off_loss_final).abs() < 5e-3,
                "post-step eval mismatch tie_weights={tie_weights}: ref={ref_loss_final} off={off_loss_final}"
            );
        }
    }

    #[test]
    fn offloaded_lowrank_checkpoint_resume_is_residency_independent() {
        let _guard = cuda_test_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(9991);
        let config = OctonionTransformerConfig {
            vocab_size: 32,
            d_model: 16,
            n_heads: 2,
            seq_len: 8,
            d_ff: 64,
            n_layers: 3,
            pad_token_id: 0,
            tie_weights: true,
            moe_enabled: false,
            moe_experts: 4,
            moe_start_layer: 0,
        };
        let rank = 4;
        let one_block = min_block_vram_budget_bytes(&config, rank);
        let total = total_lowrank_factor_bytes(&config, rank);

        let (mut m1, mut opt1) =
            OffloadedLowRankModel::new_initialized(config.clone(), rank, &device, one_block, 0.95, 0.1, true)
                .unwrap();

        let make_batch = |step: usize| {
            Tensor::<2, Int>::from_data(
                TensorData::new((0..16).map(|i| ((i + step * 3) % 31 + 1) as i32).collect::<Vec<_>>(), [2, 8]),
                &device,
            )
        };

        for step in 1..=2 {
            opt1.zero_grad();
            m1.forward_backward_step(make_batch(step), &device, &mut opt1).unwrap();
            m1.apply_optimizer_step(&mut opt1, 0.01).unwrap();
        }

        // Force one factor resident in VRAM before saving checkpoint to prove residency independence.
        let first_id = m1.blocks[0].qkv_projection.a_id;
        let _ = m1.factors.admit_and_pin(first_id, &device).unwrap();
        m1.factors.unpin(first_id).unwrap();
        assert!(m1.factors.residency.is_resident(first_id));

        let dir = std::env::temp_dir().join(format!("octox-offload-ckpt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        m1.save_checkpoint(dir.join("model.bin")).unwrap();
        opt1.save_file(dir.join("optimizer.bin")).unwrap();

        // Continue uninterrupted run (steps 3..=4)
        let mut losses_unint = Vec::new();
        for step in 3..=4 {
            opt1.zero_grad();
            let out = m1.forward_backward_step(make_batch(step), &device, &mut opt1).unwrap();
            losses_unint.push(out.loss_value);
            m1.apply_optimizer_step(&mut opt1, 0.01).unwrap();
        }

        // Resume with a DIFFERENT VRAM budget (full total) to prove residency independence!
        let mut opt2 = CpuAdamW::load_file(dir.join("optimizer.bin")).unwrap();
        let mut m2 =
            OffloadedLowRankModel::load_checkpoint(dir.join("model.bin"), config, rank, total, &opt2)
                .unwrap();
        let mut losses_resumed = Vec::new();
        for step in 3..=4 {
            opt2.zero_grad();
            let out = m2.forward_backward_step(make_batch(step), &device, &mut opt2).unwrap();
            losses_resumed.push(out.loss_value);
            m2.apply_optimizer_step(&mut opt2, 0.01).unwrap();
        }

        let _ = std::fs::remove_dir_all(&dir);
        assert_close(&losses_unint, &losses_resumed, 1e-6);
    }

    #[test]
    fn offloaded_lowrank_gradient_accumulation_matches_summed_gradients() {
        let _guard = cuda_test_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(5555);
        let config = OctonionTransformerConfig {
            vocab_size: 32,
            d_model: 16,
            n_heads: 2,
            seq_len: 8,
            d_ff: 64,
            n_layers: 2,
            pad_token_id: 0,
            tie_weights: true,
            moe_enabled: false,
            moe_experts: 4,
            moe_start_layer: 0,
        };
        let rank = 4;
        let budget = min_block_vram_budget_bytes(&config, rank);
        let (mut m, mut opt) =
            OffloadedLowRankModel::new_initialized(config, rank, &device, budget, 0.95, 0.0, true)
                .unwrap();

        let b1 = Tensor::<2, Int>::from_data(TensorData::new((0..8).map(|i| (i % 31 + 1) as i32).collect::<Vec<_>>(), [1, 8]), &device);
        let b2 = Tensor::<2, Int>::from_data(TensorData::new((8..16).map(|i| (i % 31 + 1) as i32).collect::<Vec<_>>(), [1, 8]), &device);

        // Single grad from b1
        opt.zero_grad();
        m.forward_backward_step(b1.clone(), &device, &mut opt).unwrap();
        let g1_norm = opt.global_grad_norm();

        // Accumulated grad from b1 + b2
        m.forward_backward_step(b2.clone(), &device, &mut opt).unwrap();
        let g_acc = opt.params[m.blocks[0].qkv_projection.a_opt_idx].grad.clone();
        assert!(g1_norm > 0.0);

        // Compute b2 alone
        opt.zero_grad();
        m.forward_backward_step(b2, &device, &mut opt).unwrap();
        let g2 = opt.params[m.blocks[0].qkv_projection.a_opt_idx].grad.clone();
        opt.zero_grad();
        m.forward_backward_step(b1, &device, &mut opt).unwrap();
        let g1 = opt.params[m.blocks[0].qkv_projection.a_opt_idx].grad.clone();
        let expected: Vec<f32> = g1.iter().zip(&g2).map(|(a, b)| a + b).collect();
        assert_close(&g_acc, &expected, 1e-5);
    }

    #[test]
    fn cuda_event_ordering_and_elapsed_time() {
        let _guard = cuda_test_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let _device = Device::cuda(0).autodiff();
        let s1 = CudaTransferStream::new_non_blocking().unwrap();
        let s2 = CudaTransferStream::new_non_blocking().unwrap();
        let start = CudaEventHandle::new_timed().unwrap();
        let mid = CudaEventHandle::new_timed().unwrap();
        let end = CudaEventHandle::new_timed().unwrap();

        start.record(s1.raw()).unwrap();
        mid.record(s1.raw()).unwrap();
        // Order s2 strictly after s1's `mid` event without blocking the CPU.
        mid.wait_on_stream(s2.raw()).unwrap();
        end.record(s2.raw()).unwrap();
        end.synchronize().unwrap();

        assert!(start.is_complete().unwrap());
        assert!(mid.is_complete().unwrap());
        assert!(end.is_complete().unwrap());
        let elapsed = start.elapsed_ms(&mid).unwrap();
        assert!(elapsed.is_finite() && elapsed >= 0.0);
    }

    #[test]
    fn pinned_double_buffer_async_roundtrip_and_event_reuse() {
        let _guard = cuda_test_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        let mut cuda = OffloadCudaContext::new(OffloadProfile::new(true)).unwrap();

        // Issue more roundtrips than H2D pool slots (2) to force event-guarded reuse
        // and dynamic pinned buffer growth.
        for iter in 0..8usize {
            let n = if iter < 3 { 128 } else { 2048 };
            let src: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 + (iter as f32) * 10.0).collect();
            let t = cuda.upload_f32_async(&src, [n], &device).unwrap();
            // Run a compute op on the uploaded tensor to prove compute_stream waited on h2d_done.
            let doubled = t * 2.0;
            let pending = enqueue_d2h_t1(&mut cuda, doubled).unwrap();
            let dst = cuda.finish_d2h_vec(pending).unwrap();
            let expected: Vec<f32> = src.iter().map(|v| v * 2.0).collect();
            assert_close(&dst, &expected, 1e-5);
        }
        cuda.drain_transfers().unwrap();
        assert_eq!(cuda.profile.h2d_count, 8);
        assert_eq!(cuda.profile.d2h_count, 8);
        assert!(cuda.profile.h2d_bytes > 0);
        assert!(cuda.profile.d2h_bytes > 0);
        assert!(cuda.profile.peak_pinned_bytes > 0);
    }

    #[test]
    fn busy_factor_cannot_be_evicted_during_async_use() {
        let _guard = cuda_test_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        let mut cuda = OffloadCudaContext::new(OffloadProfile::new(false)).unwrap();
        let mut cache = GpuFactorCache::new(32); // holds exactly two 4-element FP32 factors

        for id in 1..=3u64 {
            cache
                .insert_host(FactorId(id), HostFactor::new(1, 4, vec![id as f32; 4]).unwrap())
                .unwrap();
        }
        let t1 = cache.admit_and_pin_async(FactorId(1), &device, &mut cuda).unwrap();
        let _t2 = cache.admit_and_pin_async(FactorId(2), &device, &mut cuda).unwrap();
        // While both factors are pinned, admitting factor 3 must be refused.
        assert!(matches!(
            cache.admit_and_pin_async(FactorId(3), &device, &mut cuda),
            Err(OffloadError::Residency(ResidencyError::PinnedFactorsExceedBudget { .. }))
        ));
        // Unpin factor 2 only: factor 1 remains pinned, so admitting factor 3 must evict 2, never 1.
        cache.unpin(FactorId(2)).unwrap();
        let _t3 = cache.admit_and_pin_async(FactorId(3), &device, &mut cuda).unwrap();
        assert!(cache.residency.is_resident(FactorId(1)));
        assert!(!cache.residency.is_resident(FactorId(2)));
        assert!(cache.residency.is_resident(FactorId(3)));
        // Explicitly attempting to evict a pinned factor must fail.
        assert!(cache.evict(FactorId(1)).is_err());
        // Verify factor 1's GPU data remained intact.
        let p = enqueue_d2h_t2(&mut cuda, t1).unwrap();
        assert_close(&cuda.finish_d2h_vec(p).unwrap(), &[1.0; 4], 1e-6);
        cache.unpin(FactorId(1)).unwrap();
        cache.unpin(FactorId(3)).unwrap();
        cache.evict(FactorId(1)).unwrap();
        assert!(!cache.residency.is_resident(FactorId(1)));
    }

    #[test]
    fn weight_update_invalidates_stale_gpu_factors_and_updates_profile() {
        let _guard = cuda_test_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(4242);
        let config = OctonionTransformerConfig {
            vocab_size: 32,
            d_model: 16,
            n_heads: 2,
            seq_len: 8,
            d_ff: 64,
            n_layers: 2,
            pad_token_id: 0,
            tie_weights: true,
            moe_enabled: false,
            moe_experts: 4,
            moe_start_layer: 0,
        };
        let rank = 4;
        let budget = min_block_vram_budget_bytes(&config, rank);
        let (mut m, mut opt) =
            OffloadedLowRankModel::new_initialized(config, rank, &device, budget, 0.95, 0.1, true)
                .unwrap();
        m.set_profiling(true).unwrap();

        let batch = Tensor::<2, Int>::from_data(
            TensorData::new((0..16).map(|i| (i % 31 + 1) as i32).collect::<Vec<_>>(), [2, 8]),
            &device,
        );
        let before_w = m
            .factors
            .residency
            .host_factor(m.blocks[0].qkv_projection.a_id)
            .unwrap()
            .values()
            .to_vec();

        opt.zero_grad();
        let out = m.forward_backward_step(batch.clone(), &device, &mut opt).unwrap();
        assert_eq!(out.missing_grads, 0);
        m.apply_optimizer_step(&mut opt, 0.05).unwrap();

        // After optimizer step, all cached GPU copies must be invalidated.
        assert_eq!(m.factors.resident_tensor_count(), 0);
        let after_w = m
            .factors
            .residency
            .host_factor(m.blocks[0].qkv_projection.a_id)
            .unwrap()
            .values()
            .to_vec();
        let max_delta = before_w
            .iter()
            .zip(&after_w)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_delta > 0.0, "expected weights to change after optimizer step");

        let prof = m.offload_profile().expect("profile should exist");
        assert!(prof.enabled);
        assert_eq!(prof.steps, 1);
        assert!(prof.h2d_count > 0);
        assert!(prof.d2h_count > 0);
        assert!(prof.h2d_bytes > 0);
        assert!(prof.d2h_bytes > 0);
    }

    fn cuda_test_lock() -> &'static std::sync::Mutex<()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        &LOCK
    }

    fn assert_close(left: &[f32], right: &[f32], tol: f32) {
        assert_eq!(left.len(), right.len());
        for (i, (a, b)) in left.iter().zip(right).enumerate() {
            assert!((a - b).abs() <= tol, "index {i}: {a} vs {b} (tol={tol})");
        }
    }
}
