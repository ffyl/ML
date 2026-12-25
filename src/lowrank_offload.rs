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
            return Err(ResidencyError::ValueCountMismatch {
                expected,
                actual: values.len(),
            });
        }
        Ok(Self { rows, cols, values })
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }
    pub fn values(&self) -> &[f32] {
        &self.values
    }
    pub fn values_mut(&mut self) -> &mut [f32] {
        &mut self.values
    }
    pub fn byte_len(&self) -> usize {
        self.values.len() * std::mem::size_of::<f32>()
    }
}

#[derive(Clone, Copy, Debug)]
struct ResidentEntry {
    bytes: usize,
    last_used: u64,
    pinned: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ResidencyError {
    InvalidShape,
    SizeOverflow,
    ValueCountMismatch {
        expected: usize,
        actual: usize,
    },
    DuplicateFactor(FactorId),
    MissingFactor(FactorId),
    FactorExceedsBudget {
        factor_bytes: usize,
        budget_bytes: usize,
    },
    PinnedFactorsExceedBudget {
        required_bytes: usize,
        budget_bytes: usize,
    },
}

impl std::fmt::Display for ResidencyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidShape => write!(f, "factor dimensions must be positive"),
            Self::SizeOverflow => write!(f, "factor size overflowed usize"),
            Self::ValueCountMismatch { expected, actual } => {
                write!(f, "factor has {actual} values, expected {expected}")
            }
            Self::DuplicateFactor(id) => write!(f, "factor {:?} already exists", id),
            Self::MissingFactor(id) => write!(f, "factor {:?} does not exist", id),
            Self::FactorExceedsBudget {
                factor_bytes,
                budget_bytes,
            } => write!(
                f,
                "factor requires {factor_bytes} bytes, exceeding VRAM budget {budget_bytes}"
            ),
            Self::PinnedFactorsExceedBudget {
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "pinned factors require {required_bytes} bytes, exceeding VRAM budget {budget_bytes}"
            ),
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
        Self {
            budget_bytes,
            resident_bytes: 0,
            clock: 0,
            host: HashMap::new(),
            resident: HashMap::new(),
        }
    }

    pub fn insert_host(&mut self, id: FactorId, factor: HostFactor) -> Result<(), ResidencyError> {
        if self.host.contains_key(&id) {
            return Err(ResidencyError::DuplicateFactor(id));
        }
        self.host.insert(id, factor);
        Ok(())
    }

    pub fn host_factor(&self, id: FactorId) -> Result<&HostFactor, ResidencyError> {
        self.host.get(&id).ok_or(ResidencyError::MissingFactor(id))
    }

    pub fn host_factor_mut(&mut self, id: FactorId) -> Result<&mut HostFactor, ResidencyError> {
        self.host
            .get_mut(&id)
            .ok_or(ResidencyError::MissingFactor(id))
    }

    pub fn host_factors_iter_mut(&mut self) -> impl Iterator<Item = (&FactorId, &mut HostFactor)> {
        self.host.iter_mut()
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
        if self.resident.contains_key(&id) {
            self.release(id)?;
        }
        self.host
            .remove(&id)
            .ok_or(ResidencyError::MissingFactor(id))
    }

    /// Admit a factor and return least-recently-used victims. Pinned entries cannot
    /// be selected. The caller is responsible for actual device copies and autograd safety.
    pub fn admit(&mut self, id: FactorId) -> Result<Vec<FactorId>, ResidencyError> {
        let factor_bytes = self.host_factor(id)?.byte_len();
        if factor_bytes > self.budget_bytes {
            return Err(ResidencyError::FactorExceedsBudget {
                factor_bytes,
                budget_bytes: self.budget_bytes,
            });
        }
        self.tick();
        if let Some(entry) = self.resident.get_mut(&id) {
            entry.last_used = self.clock;
            return Ok(Vec::new());
        }

        let pinned_bytes = self
            .resident
            .values()
            .filter(|entry| entry.pinned)
            .map(|entry| entry.bytes)
            .sum::<usize>();
        if pinned_bytes + factor_bytes > self.budget_bytes {
            return Err(ResidencyError::PinnedFactorsExceedBudget {
                required_bytes: pinned_bytes + factor_bytes,
                budget_bytes: self.budget_bytes,
            });
        }

        let mut victims = Vec::new();
        while self.resident_bytes + factor_bytes > self.budget_bytes {
            let victim = self
                .resident
                .iter()
                .filter(|(_, entry)| !entry.pinned)
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(victim, _)| *victim)
                .ok_or(ResidencyError::PinnedFactorsExceedBudget {
                    required_bytes: self.resident_bytes + factor_bytes,
                    budget_bytes: self.budget_bytes,
                })?;
            let entry = self
                .resident
                .remove(&victim)
                .expect("selected resident factor");
            self.resident_bytes -= entry.bytes;
            victims.push(victim);
        }
        self.resident.insert(
            id,
            ResidentEntry {
                bytes: factor_bytes,
                last_used: self.clock,
                pinned: false,
            },
        );
        self.resident_bytes += factor_bytes;
        Ok(victims)
    }

    pub fn touch(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        self.tick();
        let entry = self
            .resident
            .get_mut(&id)
            .ok_or(ResidencyError::MissingFactor(id))?;
        entry.last_used = self.clock;
        Ok(())
    }

    pub fn pin(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        self.touch(id)?;
        self.resident
            .get_mut(&id)
            .expect("touched resident factor")
            .pinned = true;
        Ok(())
    }

    pub fn unpin(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        let entry = self
            .resident
            .get_mut(&id)
            .ok_or(ResidencyError::MissingFactor(id))?;
        entry.pinned = false;
        Ok(())
    }

    pub fn release(&mut self, id: FactorId) -> Result<(), ResidencyError> {
        let entry = self
            .resident
            .remove(&id)
            .ok_or(ResidencyError::MissingFactor(id))?;
        self.resident_bytes -= entry.bytes;
        Ok(())
    }

    pub fn is_resident(&self, id: FactorId) -> bool {
        self.resident.contains_key(&id)
    }
    pub fn is_pinned(&self, id: FactorId) -> bool {
        self.resident.get(&id).is_some_and(|entry| entry.pinned)
    }
    pub fn resident_count(&self) -> usize {
        self.resident.len()
    }
    pub fn pinned_count(&self) -> usize {
        self.resident.values().filter(|entry| entry.pinned).count()
    }
    pub fn pinned_bytes(&self) -> usize {
        self.resident
            .values()
            .filter(|entry| entry.pinned)
            .map(|entry| entry.bytes)
            .sum()
    }
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }
    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }
    pub fn host_bytes(&self) -> usize {
        self.host.values().map(HostFactor::byte_len).sum()
    }

    fn tick(&mut self) {
        self.clock = self.clock.wrapping_add(1);
    }
}

include!("lowrank_offload_cuda.rs");
include!("lowrank_offload_cpu.rs");
include!("lowrank_offload_adamw.rs");
include!("lowrank_offload_runtime.rs");

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::transformer::LowRankTransformerConfig;
    use burn::{
        module::Module,
        prelude::*,
        tensor::{Int, TensorData},
    };

    fn factor(elements: usize) -> HostFactor {
        HostFactor::new(1, elements, vec![0.0; elements]).unwrap()
    }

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
        for id in 1..=3 {
            manager.insert_host(FactorId(id), factor(4)).unwrap();
        }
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
        for id in 1..=3 {
            manager.insert_host(FactorId(id), factor(4)).unwrap();
        }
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
        assert!(matches!(
            manager.admit(FactorId(1)),
            Err(ResidencyError::FactorExceedsBudget { .. })
        ));
        assert_eq!(manager.resident_bytes(), 0);
    }

    #[test]
    fn refuses_admission_when_pinned_set_leaves_insufficient_space() {
        let mut manager = LowRankResidencyManager::new(32);
        for id in 1..=3 {
            manager.insert_host(FactorId(id), factor(4)).unwrap();
        }
        manager.admit(FactorId(1)).unwrap();
        manager.pin(FactorId(1)).unwrap();
        manager.admit(FactorId(2)).unwrap();
        manager.pin(FactorId(2)).unwrap();
        assert!(matches!(
            manager.admit(FactorId(3)),
            Err(ResidencyError::PinnedFactorsExceedBudget { .. })
        ));
        assert_eq!(manager.resident_bytes(), 32);
    }

    #[test]
    fn validates_factor_shape_and_value_count() {
        assert!(HostFactor::new(0, 1, vec![]).is_err());
        assert!(HostFactor::new(2, 2, vec![0.0; 3]).is_err());
    }

    #[test]
    fn cpu_adamw_matches_burn_adamw_and_roundtrips_checkpoint() {
        let _guard = cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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
            let g: Vec<f32> = w
                .iter()
                .zip(&target)
                .map(|(wi, ti)| 2.0 * (wi - ti))
                .collect();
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
        let _guard = cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        // Budget for exactly 2 factors of 4 f32s (16 bytes each -> 32 bytes total).
        let mut cache = GpuFactorCache::new(32);
        cache
            .insert_host(FactorId(1), HostFactor::new(2, 2, vec![1.0; 4]).unwrap())
            .unwrap();
        cache
            .insert_host(FactorId(2), HostFactor::new(2, 2, vec![2.0; 4]).unwrap())
            .unwrap();
        cache
            .insert_host(FactorId(3), HostFactor::new(2, 2, vec![3.0; 4]).unwrap())
            .unwrap();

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
        cache
            .residency
            .host_factor_mut(FactorId(3))
            .unwrap()
            .values_mut()
            .fill(9.0);
        cache.invalidate_all();
        assert_eq!(cache.resident_tensor_count(), 0);
        let t3_new = cache.admit_and_pin(FactorId(3), &device).unwrap();
        cache.unpin(FactorId(3)).unwrap();
        assert_close(&read_tensor_vec(t3_new).unwrap(), &[9.0; 4], 0.0);
    }

    #[test]
    fn offloaded_lowrank_matches_standard_lowrank_forward_backward_and_steps() {
        let _guard = cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        use crate::models::transformer::LowRankTransformer;
        use burn::optim::{AdamWConfig, GradientsParams};

        for tie_weights in [false, true] {
            let device = Device::cuda(0).autodiff();
            device.seed(4242 + u64::from(tie_weights));
            let config = LowRankTransformerConfig {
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
                LowRankTransformer::new_with_lowrank_rank(config.clone(), &device, rank)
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
                let tok_vals: Vec<i32> =
                    (0..16).map(|i| ((i + step * 5) % 31 + 1) as i32).collect();
                let batch = Tensor::<2, Int>::from_data(TensorData::new(tok_vals, [2, 8]), &device);

                // Standard GPU LowRank step
                let ref_logits = ref_model.forward(batch.clone()).unwrap();
                let ref_loss_t = ref_model
                    .next_token_loss(ref_logits, batch.clone())
                    .unwrap();
                let ref_loss_val = read_scalar_f32(ref_loss_t.clone().detach()).unwrap();
                let ref_grads = ref_loss_t.backward();
                let ref_gp = GradientsParams::from_grads(ref_grads, &ref_model);
                ref_model = ref_opt.step(0.01, ref_model, ref_gp);

                // Offloaded CPU LowRank step
                off_opt.zero_grad();
                let out = off_model
                    .forward_backward_step(batch, &device, &mut off_opt)
                    .unwrap();
                assert_eq!(
                    out.missing_grads, 0,
                    "tie_weights={tie_weights} step={step}"
                );
                // BF16 operand rounding can flip a quantization boundary after
                // an optimizer update; allow a small step-to-step drift.
                assert!(
                    (ref_loss_val - out.loss_value).abs() < 5e-4,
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
            let probe =
                Tensor::<2, Int>::from_data(TensorData::new(probe_vals.clone(), [2, 8]), &device);
            let ref_eval = ref_model.valid().forward(probe.clone()).unwrap();
            let off_eval = off_model.forward_eval(probe, &device).unwrap();
            let ref_loss_final = read_scalar_f32(
                ref_model
                    .valid()
                    .next_token_loss(
                        ref_eval,
                        Tensor::<2, Int>::from_data(
                            TensorData::new(probe_vals.clone(), [2, 8]),
                            &device,
                        ),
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
        let _guard = cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(9991);
        let config = LowRankTransformerConfig {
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

        let (mut m1, mut opt1) = OffloadedLowRankModel::new_initialized(
            config.clone(),
            rank,
            &device,
            one_block,
            0.95,
            0.1,
            true,
        )
        .unwrap();

        let make_batch = |step: usize| {
            Tensor::<2, Int>::from_data(
                TensorData::new(
                    (0..16)
                        .map(|i| ((i + step * 3) % 31 + 1) as i32)
                        .collect::<Vec<_>>(),
                    [2, 8],
                ),
                &device,
            )
        };

        for step in 1..=2 {
            opt1.zero_grad();
            m1.forward_backward_step(make_batch(step), &device, &mut opt1)
                .unwrap();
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
            let out = m1
                .forward_backward_step(make_batch(step), &device, &mut opt1)
                .unwrap();
            losses_unint.push(out.loss_value);
            m1.apply_optimizer_step(&mut opt1, 0.01).unwrap();
        }

        // Resume with a DIFFERENT VRAM budget (full total) to prove residency independence!
        let mut opt2 = CpuAdamW::load_file(dir.join("optimizer.bin")).unwrap();
        let mut m2 = OffloadedLowRankModel::load_checkpoint(
            dir.join("model.bin"),
            config,
            rank,
            total,
            &opt2,
        )
        .unwrap();
        let mut losses_resumed = Vec::new();
        for step in 3..=4 {
            opt2.zero_grad();
            let out = m2
                .forward_backward_step(make_batch(step), &device, &mut opt2)
                .unwrap();
            losses_resumed.push(out.loss_value);
            m2.apply_optimizer_step(&mut opt2, 0.01).unwrap();
        }

        let _ = std::fs::remove_dir_all(&dir);
        assert_close(&losses_unint, &losses_resumed, 1e-6);
    }

    #[test]
    fn offloaded_lowrank_gradient_accumulation_matches_summed_gradients() {
        let _guard = cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(5555);
        let config = LowRankTransformerConfig {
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

        let b1 = Tensor::<2, Int>::from_data(
            TensorData::new(
                (0..8).map(|i| (i % 31 + 1) as i32).collect::<Vec<_>>(),
                [1, 8],
            ),
            &device,
        );
        let b2 = Tensor::<2, Int>::from_data(
            TensorData::new(
                (8..16).map(|i| (i % 31 + 1) as i32).collect::<Vec<_>>(),
                [1, 8],
            ),
            &device,
        );

        // Single grad from b1
        opt.zero_grad();
        m.forward_backward_step(b1.clone(), &device, &mut opt)
            .unwrap();
        let g1_norm = opt.global_grad_norm();

        // Accumulated grad from b1 + b2
        m.forward_backward_step(b2.clone(), &device, &mut opt)
            .unwrap();
        let g_acc = opt.params[m.blocks[0].qkv_projection.a_opt_idx]
            .grad
            .clone();
        assert!(g1_norm > 0.0);

        // Compute b2 alone
        opt.zero_grad();
        m.forward_backward_step(b2, &device, &mut opt).unwrap();
        let g2 = opt.params[m.blocks[0].qkv_projection.a_opt_idx]
            .grad
            .clone();
        opt.zero_grad();
        m.forward_backward_step(b1, &device, &mut opt).unwrap();
        let g1 = opt.params[m.blocks[0].qkv_projection.a_opt_idx]
            .grad
            .clone();
        let expected: Vec<f32> = g1.iter().zip(&g2).map(|(a, b)| a + b).collect();
        assert_close(&g_acc, &expected, 1e-5);
    }

    #[test]
    fn cuda_event_ordering_and_elapsed_time() {
        let _guard = cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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
        let _guard = cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        let mut cuda = OffloadCudaContext::new(OffloadProfile::new(true)).unwrap();

        // Issue more roundtrips than H2D pool slots (2) to force event-guarded reuse
        // and dynamic pinned buffer growth.
        for iter in 0..8usize {
            let n = if iter < 3 { 128 } else { 2048 };
            let src: Vec<f32> = (0..n)
                .map(|i| (i as f32) * 0.25 + (iter as f32) * 10.0)
                .collect();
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
        let _guard = cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        let mut cuda = OffloadCudaContext::new(OffloadProfile::new(false)).unwrap();
        let mut cache = GpuFactorCache::new(32); // holds exactly two 4-element FP32 factors

        for id in 1..=3u64 {
            cache
                .insert_host(
                    FactorId(id),
                    HostFactor::new(1, 4, vec![id as f32; 4]).unwrap(),
                )
                .unwrap();
        }
        let t1 = cache
            .admit_and_pin_async(FactorId(1), &device, &mut cuda)
            .unwrap();
        let _t2 = cache
            .admit_and_pin_async(FactorId(2), &device, &mut cuda)
            .unwrap();
        // While both factors are pinned, admitting factor 3 must be refused.
        assert!(matches!(
            cache.admit_and_pin_async(FactorId(3), &device, &mut cuda),
            Err(OffloadError::Residency(
                ResidencyError::PinnedFactorsExceedBudget { .. }
            ))
        ));
        // Unpin factor 2 only: factor 1 remains pinned, so admitting factor 3 must evict 2, never 1.
        cache.unpin(FactorId(2)).unwrap();
        let _t3 = cache
            .admit_and_pin_async(FactorId(3), &device, &mut cuda)
            .unwrap();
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
        let _guard = cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(4242);
        let config = LowRankTransformerConfig {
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
            TensorData::new(
                (0..16).map(|i| (i % 31 + 1) as i32).collect::<Vec<_>>(),
                [2, 8],
            ),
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
        let out = m
            .forward_backward_step(batch.clone(), &device, &mut opt)
            .unwrap();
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
        assert!(
            max_delta > 0.0,
            "expected weights to change after optimizer step"
        );

        let prof = m.offload_profile().expect("profile should exist");
        assert!(prof.enabled);
        assert_eq!(prof.steps, 1);
        assert!(prof.h2d_count > 0);
        assert!(prof.d2h_count > 0);
        assert!(prof.h2d_bytes > 0);
        assert!(prof.d2h_bytes > 0);
    }

    fn make_synthetic_adamw_case() -> (CpuAdamW, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        // Shapes exercise chunk splits (>32768), exact AVX2 multiples, unaligned tails,
        // zero weight decay, nonzero weight decay, and an inactive param (has_grad = false).
        let specs: [(&str, usize, f32, bool); 5] = [
            ("embed", 100_003, 0.1, true),
            ("norm_no_wd", 2048, 0.0, true),
            ("factor_a", 65_541, 0.1, true),
            ("factor_b", 32_768, 0.05, true),
            ("inactive_expert", 40_000, 0.1, false),
        ];
        let mut opt = CpuAdamW::new(CpuAdamWConfig {
            beta_1: 0.9,
            beta_2: 0.95,
            epsilon: 1e-5,
        });
        let mut params = Vec::new();
        let mut grads = Vec::new();
        for (i, (name, len, wd, active)) in specs.into_iter().enumerate() {
            let idx = opt.register_param(name, vec![len], wd);
            assert_eq!(idx, i);
            let p: Vec<f32> = (0..len)
                .map(|j| (((j * 17 + i * 31) % 997) as f32 / 997.0 - 0.5) * 0.4)
                .collect();
            let g: Vec<f32> = (0..len)
                .map(|j| (((j * 29 + i * 13) % 883) as f32 / 883.0 - 0.5) * 0.25)
                .collect();
            params.push(p);
            grads.push(if active { g } else { Vec::new() });
        }
        (opt, params, grads)
    }

    #[test]
    fn cpu_adamw_parallel_and_simd_match_sequential_exact_state() {
        let (base_opt, base_params, grads) = make_synthetic_adamw_case();
        let lr = 3e-3_f64;

        // Reference sequential run over 4 steps (exercises time=1..=4, bias correction, decay, zero_grad).
        let mut ref_opt = base_opt.clone();
        let mut ref_params = base_params.clone();
        for step in 0..4u32 {
            for (i, g) in grads.iter().enumerate() {
                if !g.is_empty() {
                    let scaled: Vec<f32> =
                        g.iter().map(|&v| v * (1.0 + step as f32 * 0.1)).collect();
                    ref_opt.accumulate_grad(i, &scaled).unwrap();
                }
            }
            let mut batch: Vec<(usize, &mut [f32])> = ref_params
                .iter_mut()
                .enumerate()
                .map(|(i, v)| (i, v.as_mut_slice()))
                .collect();
            ref_opt
                .step_params_batch_sequential(&mut batch, lr, true)
                .unwrap();
        }

        for threads in [1usize, 2, 4, 6, 12] {
            for use_simd in [false, true] {
                let mut test_opt = base_opt.clone();
                let mut test_params = base_params.clone();
                for step in 0..4u32 {
                    for (i, g) in grads.iter().enumerate() {
                        if !g.is_empty() {
                            let scaled: Vec<f32> =
                                g.iter().map(|&v| v * (1.0 + step as f32 * 0.1)).collect();
                            test_opt.accumulate_grad(i, &scaled).unwrap();
                        }
                    }
                    let mut batch: Vec<(usize, &mut [f32])> = test_params
                        .iter_mut()
                        .enumerate()
                        .map(|(i, v)| (i, v.as_mut_slice()))
                        .collect();
                    test_opt
                        .step_params_batch_with_threads(&mut batch, lr, true, threads, use_simd)
                        .unwrap();
                }

                for i in 0..ref_params.len() {
                    assert_eq!(
                        test_opt.params[i].time, ref_opt.params[i].time,
                        "time mismatch param={i} threads={threads} simd={use_simd}"
                    );
                    assert_eq!(
                        test_opt.params[i].has_grad, false,
                        "has_grad should be cleared param={i} threads={threads} simd={use_simd}"
                    );
                    assert!(
                        test_opt.params[i].grad.iter().all(|&x| x == 0.0),
                        "grad should be zeroed param={i} threads={threads} simd={use_simd}"
                    );
                    let max_p_diff = ref_params[i]
                        .iter()
                        .zip(&test_params[i])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    let max_m_diff = ref_opt.params[i]
                        .m
                        .iter()
                        .zip(&test_opt.params[i].m)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    let max_v_diff = ref_opt.params[i]
                        .v
                        .iter()
                        .zip(&test_opt.params[i].v)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_p_diff <= 1e-7,
                        "param diff {max_p_diff:e} param={i} threads={threads} simd={use_simd}"
                    );
                    assert!(
                        max_m_diff <= 1e-7,
                        "m diff {max_m_diff:e} param={i} threads={threads} simd={use_simd}"
                    );
                    assert!(
                        max_v_diff <= 1e-7,
                        "v diff {max_v_diff:e} param={i} threads={threads} simd={use_simd}"
                    );
                }
                // Inactive param must remain untouched (time == 0).
                assert_eq!(test_opt.params[4].time, 0);
                assert_eq!(test_params[4], base_params[4]);
            }
        }
    }

    #[test]
    fn cpu_grad_norm_and_clip_parallel_match_sequential() {
        let (base_opt, _params, grads) = make_synthetic_adamw_case();
        let mut opt_ref = base_opt.clone();
        for (i, g) in grads.iter().enumerate() {
            if !g.is_empty() {
                opt_ref.accumulate_grad(i, g).unwrap();
            }
        }
        let ref_norm = opt_ref.global_grad_norm_sequential();
        let max_norm = (ref_norm * 0.5) as f32;
        let (ref_before, ref_after) = opt_ref.clip_global_grad_norm_sequential(max_norm).unwrap();
        assert!(ref_after <= f64::from(max_norm) * (1.0 + 1e-6));

        for threads in [1usize, 2, 4, 6, 12] {
            for use_simd in [false, true] {
                let mut opt = base_opt.clone();
                for (i, g) in grads.iter().enumerate() {
                    if !g.is_empty() {
                        opt.accumulate_grad(i, g).unwrap();
                    }
                }
                let got_norm = opt.global_grad_norm_with_threads(threads, use_simd);
                let rel_err = (got_norm - ref_norm).abs() / ref_norm.max(1e-12);
                assert!(
                    rel_err < 1e-12,
                    "norm rel_err={rel_err:e} threads={threads} simd={use_simd}"
                );
                let (before, after) = opt
                    .clip_global_grad_norm_with_threads(max_norm, threads, use_simd)
                    .unwrap();
                assert!((before - ref_before).abs() / ref_before.max(1e-12) < 1e-12);
                assert!((after - ref_after).abs() / ref_after.max(1e-12) < 1e-12);
                for i in 0..opt.params.len() {
                    let max_g_diff = opt_ref.params[i]
                        .grad
                        .iter()
                        .zip(&opt.params[i].grad)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_g_diff <= 1e-7,
                        "clipped grad diff={max_g_diff:e} param={i} threads={threads} simd={use_simd}"
                    );
                }
            }
        }
    }

    #[test]
    fn cpu_adamw_batch_rejects_duplicate_indices_without_mutating_state() {
        let mut opt = CpuAdamW::new(CpuAdamWConfig::default());
        let i0 = opt.register_param("w0", vec![16], 0.1);
        opt.accumulate_grad(i0, &[1.0; 16]).unwrap();
        let mut a = vec![2.0_f32; 16];
        let mut b = vec![2.0_f32; 16];
        let mut batch = vec![(i0, a.as_mut_slice()), (i0, b.as_mut_slice())];
        let err = opt.step_params_batch_with_threads(&mut batch, 0.01, true, 4, true);
        assert!(err.is_err());
        assert_eq!(opt.params[i0].time, 0);
        assert!(opt.params[i0].has_grad);
        assert_eq!(a, vec![2.0_f32; 16]);
    }

    #[test]
    fn cpu_adamw_parallel_checkpoint_resume_matches_uninterrupted() {
        let (base_opt, base_params, grads) = make_synthetic_adamw_case();
        let lr = 3e-3_f64;

        let mut opt_unint = base_opt.clone();
        let mut p_unint = base_params.clone();
        for _step in 0..4 {
            for (i, g) in grads.iter().enumerate() {
                if !g.is_empty() {
                    opt_unint.accumulate_grad(i, g).unwrap();
                }
            }
            let mut batch: Vec<(usize, &mut [f32])> = p_unint
                .iter_mut()
                .enumerate()
                .map(|(i, v)| (i, v.as_mut_slice()))
                .collect();
            opt_unint
                .step_params_batch_sequential(&mut batch, lr, true)
                .unwrap();
        }

        let mut opt_res = base_opt;
        let mut p_res = base_params;
        for step in 0..4 {
            for (i, g) in grads.iter().enumerate() {
                if !g.is_empty() {
                    opt_res.accumulate_grad(i, g).unwrap();
                }
            }
            let mut batch: Vec<(usize, &mut [f32])> = p_res
                .iter_mut()
                .enumerate()
                .map(|(i, v)| (i, v.as_mut_slice()))
                .collect();
            opt_res
                .step_params_batch_with_threads(&mut batch, lr, true, 6, true)
                .unwrap();
            if step == 1 {
                let mut bytes = Vec::new();
                opt_res.save_to_writer(&mut bytes).unwrap();
                opt_res = CpuAdamW::load_from_reader(&mut bytes.as_slice()).unwrap();
            }
        }

        for i in 0..p_unint.len() {
            assert_eq!(opt_res.params[i].time, opt_unint.params[i].time);
            assert_close(&p_res[i], &p_unint[i], 1e-7);
            assert_close(&opt_res.params[i].m, &opt_unint.params[i].m, 1e-7);
            assert_close(&opt_res.params[i].v, &opt_unint.params[i].v, 1e-7);
        }
    }

    #[test]
    fn cpu_adamw_parallel_gradient_accumulation_matches_summed_grads() {
        let (base_opt, base_params, grads) = make_synthetic_adamw_case();
        let lr = 2e-3_f64;

        let mut opt_acc = base_opt.clone();
        let mut p_acc = base_params.clone();
        let mut opt_sum = base_opt;
        let mut p_sum = base_params;

        for (i, g) in grads.iter().enumerate() {
            if g.is_empty() {
                continue;
            }
            let g1: Vec<f32> = g.iter().map(|&x| x * 0.4).collect();
            let g2: Vec<f32> = g.iter().map(|&x| x * 0.6).collect();
            opt_acc.accumulate_grad(i, &g1).unwrap();
            opt_acc.accumulate_grad(i, &g2).unwrap();
            let gs: Vec<f32> = g1.iter().zip(&g2).map(|(a, b)| a + b).collect();
            opt_sum.accumulate_grad(i, &gs).unwrap();
        }

        opt_acc
            .clip_global_grad_norm_with_threads(1.0, 6, true)
            .unwrap();
        opt_sum.clip_global_grad_norm_sequential(1.0).unwrap();

        let mut b_acc: Vec<(usize, &mut [f32])> = p_acc
            .iter_mut()
            .enumerate()
            .map(|(i, v)| (i, v.as_mut_slice()))
            .collect();
        let mut b_sum: Vec<(usize, &mut [f32])> = p_sum
            .iter_mut()
            .enumerate()
            .map(|(i, v)| (i, v.as_mut_slice()))
            .collect();
        opt_acc
            .step_params_batch_with_threads(&mut b_acc, lr, true, 6, true)
            .unwrap();
        opt_sum
            .step_params_batch_sequential(&mut b_sum, lr, true)
            .unwrap();

        for i in 0..p_sum.len() {
            assert_close(&p_acc[i], &p_sum[i], 1e-7);
            assert_close(&opt_acc.params[i].m, &opt_sum.params[i].m, 1e-7);
            assert_close(&opt_acc.params[i].v, &opt_sum.params[i].v, 1e-7);
        }
    }

    #[test]
    fn demand_paged_moe_matches_resident_forward_and_gradients() {
        let _guard = cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(4242);
        let config = LowRankTransformerConfig {
            vocab_size: 32,
            d_model: 32,
            n_heads: 4,
            seq_len: 8,
            d_ff: 128,
            n_layers: 2,
            pad_token_id: 0,
            tie_weights: true,
            moe_enabled: true,
            moe_experts: 4,
            moe_start_layer: 1,
        };
        let rank = 4;
        let aux_coeff = 0.01_f32;
        let resident = crate::models::transformer::LowRankTransformer::new_with_lowrank_rank(
            config.clone(),
            &device,
            rank,
        )
        .unwrap();

        let batch = Tensor::<2, Int>::from_data(
            TensorData::new(
                vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
                [2, 8],
            ),
            &device,
        );

        // Resident forward + backward reference.
        let (res_logits, res_aux, res_active) = resident
            .forward_with_aux_loss_and_routing(batch.clone())
            .unwrap();
        let res_logits_vec = read_tensor_vec(res_logits.clone()).unwrap();
        let res_ce = CrossEntropyLoss::new(Some(0), &device).forward(
            res_logits.slice([0..2, 0..7, 0..32]).reshape([14, 32]),
            batch.clone().slice([0..2, 1..8]).reshape([14]),
        );
        let res_total_loss = res_ce + res_aux.mul_scalar(aux_coeff);
        let res_loss_val = read_tensor_vec(res_total_loss.clone().detach()).unwrap()[0];
        let res_grads = res_total_loss.backward();

        // Snapshot resident gradients for MoE layer 1 router & active experts.
        let res_rw_g = read_tensor_vec(
            resident.blocks[1]
                .moe_router
                .as_ref()
                .unwrap()
                .weight
                .grad(&res_grads)
                .expect("resident router weight grad"),
        )
        .unwrap();
        let res_rb_g = read_tensor_vec(
            resident.blocks[1]
                .moe_router
                .as_ref()
                .unwrap()
                .bias
                .as_ref()
                .unwrap()
                .grad(&res_grads)
                .expect("resident router bias grad"),
        )
        .unwrap();
        let mut res_exp_a_grads: Vec<Option<Vec<f32>>> = Vec::new();
        for e in 0..config.moe_experts {
            let g_opt = if e == 0 {
                resident.blocks[1].ffn_expand.lowrank.a.grad(&res_grads)
            } else {
                resident.blocks[1].moe_extra_experts[e - 1]
                    .expand
                    .lowrank
                    .a
                    .grad(&res_grads)
            };
            res_exp_a_grads.push(g_opt.map(|g| read_tensor_vec(g).unwrap()));
        }

        // Convert to Demand-Paged OffloadedLowRankModel with minimum VRAM budget.
        let min_budget = min_block_vram_budget_bytes(&config, rank);
        let (mut offloaded, mut opt) = OffloadedLowRankModel::from_transformer(
            resident,
            config.clone(),
            rank,
            min_budget,
            0.95,
            0.1,
            true,
        )
        .unwrap();
        offloaded.moe_aux_loss_coefficient = aux_coeff;

        // Forward equivalence.
        let off_logits = offloaded.forward_eval(batch.clone(), &device).unwrap();
        let off_logits_vec = read_tensor_vec(off_logits).unwrap();
        let max_logit_diff = res_logits_vec
            .iter()
            .zip(&off_logits_vec)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_logit_diff < 1e-4,
            "MoE forward logits mismatch: max_diff={max_logit_diff}"
        );

        // Backward equivalence.
        opt.zero_grad();
        let step_out = offloaded
            .forward_backward_step(batch, &device, &mut opt)
            .unwrap();
        assert_eq!(step_out.missing_grads, 0);
        assert!(
            (step_out.loss_value - res_loss_val).abs() < 1e-4,
            "MoE loss mismatch: off={} res={}",
            step_out.loss_value,
            res_loss_val
        );
        assert_eq!(step_out.active_experts_by_layer[1], res_active[1]);

        let (rw_idx, rb_idx) = match &offloaded.blocks[1].moe_router {
            Some((_, wi, _, bi)) => (*wi, *bi),
            None => panic!("expected MoE router on layer 1"),
        };
        let rw_diff = res_rw_g
            .iter()
            .zip(&opt.params[rw_idx].grad)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let rb_diff = res_rb_g
            .iter()
            .zip(&opt.params[rb_idx].grad)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(rw_diff < 1e-4, "router weight grad max_diff={rw_diff}");
        assert!(rb_diff < 1e-4, "router bias grad max_diff={rb_diff}");

        // Active expert grads match; inactive experts have no grad and do not change.
        let mut before_inactive: Vec<(FactorId, Vec<f32>)> = Vec::new();
        for e in 0..config.moe_experts {
            let (exp_lr, con_lr) = offloaded.expert_lr_ids(1, e);
            if res_active[1][e] {
                assert!(opt.params[exp_lr.a_opt_idx].has_grad);
                assert!(opt.params[exp_lr.b_opt_idx].has_grad);
                assert!(opt.params[con_lr.a_opt_idx].has_grad);
                assert!(opt.params[con_lr.b_opt_idx].has_grad);
                if let Some(ref res_g) = res_exp_a_grads[e] {
                    let diff = res_g
                        .iter()
                        .zip(&opt.params[exp_lr.a_opt_idx].grad)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(diff < 1e-4, "expert {e} expand.a grad max_diff={diff}");
                }
            } else {
                assert!(!opt.params[exp_lr.a_opt_idx].has_grad);
                assert!(!opt.params[exp_lr.b_opt_idx].has_grad);
                assert!(!opt.params[con_lr.a_opt_idx].has_grad);
                assert!(!opt.params[con_lr.b_opt_idx].has_grad);
                before_inactive.push((
                    exp_lr.a_id,
                    offloaded
                        .factors
                        .residency
                        .host_factor(exp_lr.a_id)
                        .unwrap()
                        .values()
                        .to_vec(),
                ));
            }
        }

        offloaded.apply_optimizer_step(&mut opt, 1e-2).unwrap();
        for (fid, before) in before_inactive {
            let after = offloaded
                .factors
                .residency
                .host_factor(fid)
                .unwrap()
                .values();
            assert_eq!(
                before.as_slice(),
                after,
                "inactive expert {fid:?} was modified!"
            );
        }
    }

    #[test]
    fn demand_paged_moe_checkpoint_resume_and_eviction_correctness() {
        let _guard = cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(7777);
        let config = LowRankTransformerConfig {
            vocab_size: 32,
            d_model: 32,
            n_heads: 4,
            seq_len: 8,
            d_ff: 128,
            n_layers: 2,
            pad_token_id: 0,
            tie_weights: true,
            moe_enabled: true,
            moe_experts: 4,
            moe_start_layer: 1,
        };
        let rank = 4;
        let min_budget = min_block_vram_budget_bytes(&config, rank);
        let large_budget = min_budget * 8;
        let batch = Tensor::<2, Int>::from_data(
            TensorData::new(
                (0..16).map(|i| (i % 31 + 1) as i32).collect::<Vec<_>>(),
                [2, 8],
            ),
            &device,
        );

        // Large budget: verify no redundant expert reloads between fwd and bwd in one step.
        let (mut m, mut opt) = OffloadedLowRankModel::new_initialized(
            config.clone(),
            rank,
            &device,
            large_budget,
            0.95,
            0.1,
            true,
        )
        .unwrap();
        opt.zero_grad();
        let step_out = m
            .forward_backward_step(batch.clone(), &device, &mut opt)
            .unwrap();
        let active_count = step_out.active_experts_by_layer[1]
            .iter()
            .filter(|&&a| a)
            .count() as u64;
        assert!(active_count > 0);
        assert_eq!(
            m.factors.stats.expert_loads, active_count,
            "expected each active expert to load exactly once per step when budget fits"
        );
        m.apply_optimizer_step(&mut opt, 1e-2).unwrap();

        // Save V2 checkpoint regardless of GPU residency (evicted state after step).
        let dir = std::env::temp_dir().join(format!(
            "octox_moe_ckpt_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let model_path = dir.join("model.bin");
        let opt_path = dir.join("optimizer.bin");
        m.save_checkpoint(&model_path).unwrap();
        opt.save_file(&opt_path).unwrap();

        // Load back with tight budget + eager eviction and verify exact logits parity.
        let expected_logits =
            read_tensor_vec(m.forward_eval(batch.clone(), &device).unwrap()).unwrap();
        let loaded_opt = CpuAdamW::load_file(&opt_path).unwrap();
        let mut loaded_m = OffloadedLowRankModel::load_checkpoint(
            &model_path,
            config.clone(),
            rank,
            min_budget,
            &loaded_opt,
        )
        .unwrap();
        loaded_m.eager_evict_after_block = true;
        let loaded_logits =
            read_tensor_vec(loaded_m.forward_eval(batch.clone(), &device).unwrap()).unwrap();
        let max_diff = expected_logits
            .iter()
            .zip(&loaded_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff == 0.0,
            "MoE checkpoint/resume logits mismatch under eager eviction: max_diff={max_diff}"
        );
        assert!(
            loaded_m.factors.stats.expert_evictions > 0,
            "expected expert evictions under eager_evict_after_block"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "standalone CPU AdamW microbenchmark on real OctoX parameter sizes"]
    fn bench_cpu_adamw_real_octox_sizes() {
        // Real OctoX --tie-weights --matrix-kernel lowrank --rank 64 dimensions:
        // vocab=8192, d_model=2048, seq=128, d_ff=8192, n_layers=4 (~25.4M params, ~97 MiB).
        let mut specs: Vec<(String, usize, f32)> = vec![
            ("token_embedding".to_owned(), 8192 * 2048, 0.1),
            ("position_embedding".to_owned(), 128 * 2048, 0.1),
            ("final_norm".to_owned(), 2048, 0.0),
        ];
        for l in 0..4 {
            specs.push((format!("b{l}.attn_norm"), 2048, 0.0));
            specs.push((format!("b{l}.ffn_norm"), 2048, 0.0));
            specs.push((format!("b{l}.qkv.a"), 2048 * 64, 0.1));
            specs.push((format!("b{l}.qkv.b"), 64 * 6144, 0.1));
            specs.push((format!("b{l}.out.a"), 2048 * 64, 0.1));
            specs.push((format!("b{l}.out.b"), 64 * 2048, 0.1));
            specs.push((format!("b{l}.ffn_exp.a"), 2048 * 64, 0.1));
            specs.push((format!("b{l}.ffn_exp.b"), 64 * 8192, 0.1));
            specs.push((format!("b{l}.ffn_ctr.a"), 8192 * 64, 0.1));
            specs.push((format!("b{l}.ffn_ctr.b"), 64 * 2048, 0.1));
        }

        let total_elems: usize = specs.iter().map(|s| s.1).sum();
        println!(
            "OctoX LowRank CPU AdamW microbench: {} params, {:.2}M f32 ({:.2} MiB weights, {:.2} MiB p+m+v+g)",
            specs.len(),
            total_elems as f64 / 1e6,
            (total_elems * 4) as f64 / (1024.0 * 1024.0),
            (total_elems * 16) as f64 / (1024.0 * 1024.0),
        );

        let mut base_opt = CpuAdamW::new(CpuAdamWConfig::default());
        let mut base_params = Vec::with_capacity(specs.len());
        let mut base_grads = Vec::with_capacity(specs.len());
        for (idx, (name, len, wd)) in specs.iter().enumerate() {
            base_opt.register_param(name.clone(), vec![*len], *wd);
            let p: Vec<f32> = (0..*len)
                .map(|j| (((j.wrapping_mul(2654435761) ^ idx) & 0x3ff) as f32 / 1024.0 - 0.5) * 0.1)
                .collect();
            let g: Vec<f32> = (0..*len)
                .map(|j| {
                    (((j.wrapping_mul(1597334677) ^ idx) & 0x3ff) as f32 / 1024.0 - 0.5) * 0.05
                })
                .collect();
            base_params.push(p);
            base_grads.push(g);
        }

        let warmup = 10usize;
        let measured = 40usize;
        let lr = 3e-3_f64;

        let configs: Vec<(&str, bool, usize, bool)> = vec![
            ("seq-scalar", true, 1, false),
            ("1t-avx2", false, 1, true),
            ("2t-avx2", false, 2, true),
            ("4t-avx2", false, 4, true),
            ("6t-avx2", false, 6, true),
            ("12t-avx2", false, 12, true),
            ("6t-scalar", false, 6, false),
        ];

        let mut ref_norm = 0.0_f64;
        let mut ref_p0_sample = Vec::new();
        let mut seq_gn_ms = 0.0_f64;
        let mut seq_opt_ms = 0.0_f64;

        println!(
            "{:<12} {:>10} {:>10} {:>10} {:>9} {:>9} {:>12} {:>12}",
            "mode",
            "norm_ms",
            "clip_ms",
            "adamw_ms",
            "gn_spdp",
            "opt_spdp",
            "norm_rel_e",
            "max_p_diff"
        );

        for (label, is_seq, threads, simd) in configs {
            let mut opt = base_opt.clone();
            let mut params = base_params.clone();
            let mut sum_gn = 0.0_f64;
            let mut sum_clip = 0.0_f64;
            let mut sum_opt = 0.0_f64;
            let mut last_norm = 0.0_f64;

            for iter in 0..(warmup + measured) {
                // Re-populate gradients without clearing via step (`zero_grad_after=false`).
                for (i, g) in base_grads.iter().enumerate() {
                    opt.params[i].grad.copy_from_slice(g);
                    opt.params[i].has_grad = true;
                }
                let t0 = std::time::Instant::now();
                last_norm = if is_seq {
                    opt.global_grad_norm_sequential()
                } else {
                    opt.global_grad_norm_with_threads(threads, simd)
                };
                let t_gn = t0.elapsed().as_secs_f64() * 1000.0;

                let max_norm = (last_norm * 0.5) as f32;
                let t1 = std::time::Instant::now();
                let _ = if is_seq {
                    opt.clip_global_grad_norm_sequential(max_norm).unwrap()
                } else {
                    opt.clip_global_grad_norm_with_threads(max_norm, threads, simd)
                        .unwrap()
                };
                let t_clip = t1.elapsed().as_secs_f64() * 1000.0;

                let t2 = std::time::Instant::now();
                let mut batch: Vec<(usize, &mut [f32])> = params
                    .iter_mut()
                    .enumerate()
                    .map(|(i, v)| (i, v.as_mut_slice()))
                    .collect();
                if is_seq {
                    opt.step_params_batch_sequential(&mut batch, lr, true)
                        .unwrap();
                } else {
                    opt.step_params_batch_with_threads(&mut batch, lr, true, threads, simd)
                        .unwrap();
                }
                let t_opt = t2.elapsed().as_secs_f64() * 1000.0;

                if iter >= warmup {
                    sum_gn += t_gn;
                    sum_clip += t_clip;
                    sum_opt += t_opt;
                }
            }

            let gn_ms = sum_gn / measured as f64;
            let clip_ms = sum_clip / measured as f64;
            let opt_ms = sum_opt / measured as f64;

            if is_seq {
                ref_norm = last_norm;
                ref_p0_sample = params[0].iter().step_by(1024).copied().collect();
                seq_gn_ms = gn_ms;
                seq_opt_ms = opt_ms;
            }
            let norm_rel = (last_norm - ref_norm).abs() / ref_norm.max(1e-12);
            let max_p_diff = params[0]
                .iter()
                .step_by(1024)
                .zip(&ref_p0_sample)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);

            println!(
                "{:<12} {:>10.3} {:>10.3} {:>10.3} {:>8.2}x {:>8.2}x {:>12.3e} {:>12.3e}",
                label,
                gn_ms,
                clip_ms,
                opt_ms,
                seq_gn_ms / gn_ms.max(1e-9),
                seq_opt_ms / opt_ms.max(1e-9),
                norm_rel,
                max_p_diff,
            );
        }
    }

    fn cuda_test_lock() -> &'static std::sync::Mutex<()> {
        crate::test_support::cuda_test_lock()
    }

    fn assert_close(left: &[f32], right: &[f32], tol: f32) {
        assert_eq!(left.len(), right.len());
        for (i, (a, b)) in left.iter().zip(right).enumerate() {
            assert!((a - b).abs() <= tol, "index {i}: {a} vs {b} (tol={tol})");
        }
    }
}
