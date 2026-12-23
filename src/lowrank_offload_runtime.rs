// Working CPU-RAM offload runtime for the LowRank Transformer.
//
// Architecture:
// - All master parameters (LowRank A/B factors, embeddings, norms, optional lm_head
//   and MoE router) live permanently in CPU RAM.
// - LowRank factors are paged into a bounded LRU GPU cache (`GpuFactorCache`) backed
//   by `LowRankResidencyManager`. Active factors are pinned during block compute so
//   they can never be evicted while an autograd graph depends on them.
// - Training uses a two-phase reverse-mode checkpointed schedule:
//   1. No-grad forward pass across blocks, saving only block input activations `h_l`
//      in CPU RAM (never keeping all layer graphs or all factor tensors in VRAM).
//   2. Reverse-mode backward pass one block at a time: recompute block `l` with
//      autograd, run VJP `(h_out * grad_h).sum() + aux_coeff * aux_loss`, copy
//      parameter gradients to CPU (`CpuAdamW`), drop the block graph, and unpin the
//      block's LowRank factors.
// - Optimizer updates happen in CPU RAM via `CpuAdamW` and invalidate cached GPU
//   factor copies so the next step always uploads fresh weights.

use std::path::Path;

use burn::module::Param;
use burn::nn::{
    Gelu, Initializer,
    attention::generate_autoregressive_mask,
    loss::CrossEntropyLoss,
};
use burn::prelude::*;
use burn::tensor::{
    IndexingUpdateOp, Int, TensorData, activation::softmax, module::embedding as tensor_embedding,
};

use crate::models::transformer::{
    OctonionTransformerConfig,
};

const OFFLOAD_MODEL_MAGIC: &[u8; 8] = b"OXOM\0\0\0\x01";

#[derive(Debug)]
pub enum OffloadError {
    Residency(ResidencyError),
    InvalidParameter(String),
    InvalidConfig(String),
    Tensor(String),
    Io(std::io::Error),
    Checkpoint(String),
}

impl std::fmt::Display for OffloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Residency(e) => write!(f, "residency error: {e}"),
            Self::InvalidParameter(m) => write!(f, "invalid parameter: {m}"),
            Self::InvalidConfig(m) => write!(f, "invalid offload config: {m}"),
            Self::Tensor(m) => write!(f, "tensor error: {m}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Checkpoint(m) => write!(f, "checkpoint error: {m}"),
        }
    }
}

impl std::error::Error for OffloadError {}

impl From<ResidencyError> for OffloadError {
    fn from(e: ResidencyError) -> Self {
        Self::Residency(e)
    }
}

impl From<std::io::Error> for OffloadError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Runtime telemetry for CPU<->GPU LowRank factor paging.
#[derive(Clone, Debug, Default)]
pub struct OffloadStats {
    pub uploads: u64,
    pub cache_hits: u64,
    pub evictions: u64,
    pub invalidations: u64,
    pub bytes_uploaded: u64,
    pub peak_resident_bytes: usize,
    pub peak_resident_factors: usize,
}

/// Bounded LRU GPU cache for LowRank factor tensors backed by `LowRankResidencyManager`.
///
/// Stores **detached** (inference) GPU `Tensor<2>` copies only. Autograd variables
/// are derived transiently per-block via `.clone().require_grad()` and dropped before
/// unpinning, so no autograd graph can outlive a factor's pin.
pub struct GpuFactorCache {
    pub residency: LowRankResidencyManager,
    device_tensors: HashMap<FactorId, Tensor<2>>,
    pub stats: OffloadStats,
}

impl GpuFactorCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            residency: LowRankResidencyManager::new(budget_bytes),
            device_tensors: HashMap::new(),
            stats: OffloadStats::default(),
        }
    }

    pub fn insert_host(&mut self, id: FactorId, factor: HostFactor) -> Result<(), OffloadError> {
        self.residency.insert_host(id, factor)?;
        Ok(())
    }

    /// Ensures `id` is resident in VRAM, evicting LRU unpinned factors as needed,
    /// pins it against eviction, and returns a detached GPU handle.
    pub fn admit_and_pin(
        &mut self,
        id: FactorId,
        device: &Device,
    ) -> Result<Tensor<2>, OffloadError> {
        let victims = self.residency.admit(id)?;
        for victim in victims {
            if self.device_tensors.remove(&victim).is_some() {
                self.stats.evictions += 1;
            }
        }
        let tensor = if let Some(existing) = self.device_tensors.get(&id) {
            self.stats.cache_hits += 1;
            existing.clone()
        } else {
            let host = self.residency.host_factor(id)?;
            let shape = host.shape();
            let byte_len = host.byte_len() as u64;
            let t = Tensor::<2>::from_data(TensorData::new(host.values().to_vec(), shape), device);
            self.device_tensors.insert(id, t.clone());
            self.stats.uploads += 1;
            self.stats.bytes_uploaded += byte_len;
            t
        };
        self.residency.pin(id)?;
        let res_bytes = self.residency.resident_bytes();
        if res_bytes > self.stats.peak_resident_bytes {
            self.stats.peak_resident_bytes = res_bytes;
        }
        let res_count = self.device_tensors.len();
        if res_count > self.stats.peak_resident_factors {
            self.stats.peak_resident_factors = res_count;
        }
        Ok(tensor)
    }

    /// Async, event-guarded variant of [`admit_and_pin`] using a dedicated non-blocking
    /// CUDA transfer stream and double-buffered pinned host memory.
    pub fn admit_and_pin_async(
        &mut self,
        id: FactorId,
        device: &Device,
        cuda: &mut OffloadCudaContext,
    ) -> Result<Tensor<2>, OffloadError> {
        let victims = self.residency.admit(id)?;
        for victim in victims {
            if self.device_tensors.remove(&victim).is_some() {
                self.stats.evictions += 1;
            }
        }
        let tensor = if let Some(existing) = self.device_tensors.get(&id) {
            self.stats.cache_hits += 1;
            existing.clone()
        } else {
            let host = self.residency.host_factor(id)?;
            let shape = host.shape();
            let byte_len = host.byte_len() as u64;
            let t = cuda.upload_f32_async(host.values(), shape, device)?;
            self.device_tensors.insert(id, t.clone());
            self.stats.uploads += 1;
            self.stats.bytes_uploaded += byte_len;
            t
        };
        self.residency.pin(id)?;
        let res_bytes = self.residency.resident_bytes();
        if res_bytes > self.stats.peak_resident_bytes {
            self.stats.peak_resident_bytes = res_bytes;
        }
        let res_count = self.device_tensors.len();
        if res_count > self.stats.peak_resident_factors {
            self.stats.peak_resident_factors = res_count;
        }
        Ok(tensor)
    }

    /// Releases the eviction pin on `id` after compute using its GPU handle has finished.
    pub fn unpin(&mut self, id: FactorId) -> Result<(), OffloadError> {
        self.residency.unpin(id)?;
        Ok(())
    }

    /// Evicts a single factor from VRAM (must be unpinned).
    pub fn evict(&mut self, id: FactorId) -> Result<(), OffloadError> {
        if self.residency.is_pinned(id) {
            return Err(OffloadError::InvalidParameter(format!(
                "cannot evict pinned factor {}",
                id.0
            )));
        }
        if self.device_tensors.contains_key(&id) {
            self.residency.release(id)?;
            self.device_tensors.remove(&id);
            self.stats.evictions += 1;
        }
        Ok(())
    }

    /// Drops all cached GPU tensors and resets residency metadata (e.g. after optimizer step).
    pub fn invalidate_all(&mut self) {
        let count = self.device_tensors.len() as u64;
        self.device_tensors.clear();
        let ids: Vec<FactorId> = self.residency.resident_ids();
        for id in ids {
            let _ = self.residency.release(id);
        }
        self.stats.invalidations += count;
    }

    pub fn resident_tensor_count(&self) -> usize {
        self.device_tensors.len()
    }

    pub fn resident_bytes(&self) -> usize {
        self.residency.resident_bytes()
    }

    pub fn host_bytes(&self) -> usize {
        self.residency.host_bytes()
    }

    pub fn budget_bytes(&self) -> usize {
        self.residency.budget_bytes()
    }
}

/// CPU-resident parameter buffer for non-LowRank weights (embeddings, norms, lm_head, router).
#[derive(Clone, Debug)]
pub struct CpuTensor {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

impl CpuTensor {
    pub fn new(shape: Vec<usize>, values: Vec<f32>) -> Result<Self, OffloadError> {
        let expected: usize = shape.iter().product();
        if values.len() != expected {
            return Err(OffloadError::InvalidParameter(format!(
                "CpuTensor value count mismatch: expected {expected}, got {}",
                values.len()
            )));
        }
        Ok(Self { shape, values })
    }

    pub fn byte_len(&self) -> usize {
        self.values.len() * std::mem::size_of::<f32>()
    }

    pub fn to_tensor_1d(&self, device: &Device) -> Result<Tensor<1>, OffloadError> {
        if self.shape.len() != 1 {
            return Err(OffloadError::InvalidParameter(format!(
                "expected 1D tensor, got {:?}",
                self.shape
            )));
        }
        Ok(Tensor::<1>::from_data(
            TensorData::new(self.values.clone(), [self.shape[0]]),
            device,
        ))
    }

    pub fn to_tensor_2d(&self, device: &Device) -> Result<Tensor<2>, OffloadError> {
        if self.shape.len() != 2 {
            return Err(OffloadError::InvalidParameter(format!(
                "expected 2D tensor, got {:?}",
                self.shape
            )));
        }
        Ok(Tensor::<2>::from_data(
            TensorData::new(self.values.clone(), [self.shape[0], self.shape[1]]),
            device,
        ))
    }
}

/// Identifiers and shapes for one offloaded LowRank projection (A:[rank, in], B:[out, rank]).
#[derive(Clone, Copy, Debug)]
pub struct OffloadedLowRankIds {
    pub a_id: FactorId,
    pub b_id: FactorId,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub a_opt_idx: usize,
    pub b_opt_idx: usize,
}

#[derive(Clone, Debug)]
pub struct OffloadedBlockMeta {
    pub attention_norm: CpuTensor,
    pub attention_norm_opt_idx: usize,
    pub qkv_projection: OffloadedLowRankIds,
    pub attention_output: OffloadedLowRankIds,
    pub ffn_norm: CpuTensor,
    pub ffn_norm_opt_idx: usize,
    pub ffn_expand: OffloadedLowRankIds,
    pub ffn_contract: OffloadedLowRankIds,
    pub moe_router: Option<(CpuTensor, usize, CpuTensor, usize)>,
    pub moe_extra_experts: Vec<(OffloadedLowRankIds, OffloadedLowRankIds)>,
}

/// Timing breakdown for one forward+backward pass under CPU offload.
#[derive(Clone, Debug)]
pub struct OffloadStepOutput {
    pub loss_value: f32,
    pub forward_seconds: f64,
    pub backward_seconds: f64,
    pub active_experts_by_layer: Vec<Vec<bool>>,
    pub missing_grads: usize,
}

/// Full LowRank Transformer whose master weights live in system RAM.
///
/// Only the currently active block's LowRank factors (bounded by `vram_budget_bytes`)
/// and a single block's autograd graph exist in VRAM at any point in training.
pub struct OffloadedLowRankModel {
    pub config: OctonionTransformerConfig,
    pub lowrank_rank: usize,
    pub token_embedding: CpuTensor,
    pub token_embedding_opt_idx: usize,
    pub position_embedding: CpuTensor,
    pub position_embedding_opt_idx: usize,
    pub final_norm: CpuTensor,
    pub final_norm_opt_idx: usize,
    pub lm_head: Option<(CpuTensor, usize)>,
    pub blocks: Vec<OffloadedBlockMeta>,
    pub factors: GpuFactorCache,
    /// Optional explicit per-block factor eviction immediately after unpinning.
    /// Useful when strictly minimizing peak VRAM.
    pub eager_evict_after_block: bool,
    /// Lazily initialized CUDA transfer stream, event handles, pinned double-buffer
    /// pools, and optional CUDA-event profiler.
    pub cuda: Option<OffloadCudaContext>,
}

fn should_exclude_wd(name: &str, exclude: bool) -> bool {
    if !exclude {
        return false;
    }
    name.contains("token_embedding")
        || name.contains("position_embedding")
        || name.contains("norm")
        || name.contains("lm_head")
}

fn read_tensor_vec<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>, OffloadError> {
    t.try_into_data()
        .map_err(|e| OffloadError::Tensor(format!("device-to-host copy failed: {e}")))?
        .try_to_vec::<f32>()
        .map_err(|e| OffloadError::Tensor(format!("tensor f32 decode failed: {e}")))
}

#[allow(dead_code)]
fn read_scalar_f32(t: Tensor<1>) -> Result<f32, OffloadError> {
    let v = read_tensor_vec(t)?;
    if v.len() != 1 {
        return Err(OffloadError::Tensor(format!(
            "expected scalar tensor, got {} values",
            v.len()
        )));
    }
    Ok(v[0])
}

fn cpu_param_from_gpu_2d(p: &Param<Tensor<2>>) -> Result<CpuTensor, OffloadError> {
    let t = p.val();
    let dims = t.dims();
    let vals = read_tensor_vec(t)?;
    CpuTensor::new(dims.to_vec(), vals)
}

fn cpu_param_from_gpu_1d(p: &Param<Tensor<1>>) -> Result<CpuTensor, OffloadError> {
    let t = p.val();
    let dims = t.dims();
    let vals = read_tensor_vec(t)?;
    CpuTensor::new(dims.to_vec(), vals)
}

fn host_factor_from_gpu(p: &Param<Tensor<2>>) -> Result<HostFactor, OffloadError> {
    let t = p.val();
    let [r, c] = t.dims();
    let vals = read_tensor_vec(t)?;
    Ok(HostFactor::new(r, c, vals)?)
}

fn rms_norm_forward<const D: usize>(x: Tensor<D>, gamma: Tensor<1>, epsilon: f64) -> Tensor<D> {
    let ms = x.clone().square().mean_dim(D - 1);
    let inv = (ms + epsilon).sqrt();
    let shape = {
        let mut s = [1usize; D];
        s[D - 1] = gamma.dims()[0];
        s
    };
    (x / inv) * gamma.reshape(shape)
}

fn lowrank_forward(x: Tensor<2>, a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    x.matmul(a.transpose()).matmul(b.transpose())
}

/// Computes the minimum VRAM budget (in bytes) required to run one Transformer block's
/// LowRank projections simultaneously (needed during single-block recomputation/backward).
pub fn min_block_vram_budget_bytes(
    config: &OctonionTransformerConfig,
    lowrank_rank: usize,
) -> usize {
    let f32_bytes = std::mem::size_of::<f32>();
    let lr_bytes = |in_f: usize, out_f: usize| lowrank_rank * (in_f + out_f) * f32_bytes;
    let base = lr_bytes(config.d_model, config.d_model * 3)
        + lr_bytes(config.d_model, config.d_model)
        + lr_bytes(config.d_model, config.d_ff)
        + lr_bytes(config.d_ff, config.d_model);
    if config.moe_enabled {
        // Worst case: all experts in one MoE block may be active in one batch.
        let extra = config.moe_experts.saturating_sub(1)
            * (lr_bytes(config.d_model, config.d_ff) + lr_bytes(config.d_ff, config.d_model));
        base + extra
    } else {
        base
    }
}

/// Computes total byte size of all LowRank factors in the model.
pub fn total_lowrank_factor_bytes(
    config: &OctonionTransformerConfig,
    lowrank_rank: usize,
) -> usize {
    let f32_bytes = std::mem::size_of::<f32>();
    let lr_bytes = |in_f: usize, out_f: usize| lowrank_rank * (in_f + out_f) * f32_bytes;
    let mut total = 0usize;
    for layer in 0..config.n_layers {
        total += lr_bytes(config.d_model, config.d_model * 3);
        total += lr_bytes(config.d_model, config.d_model);
        total += lr_bytes(config.d_model, config.d_ff);
        total += lr_bytes(config.d_ff, config.d_model);
        if config.moe_enabled && layer >= config.moe_start_layer {
            let extra = config.moe_experts.saturating_sub(1);
            total += extra * (lr_bytes(config.d_model, config.d_ff) + lr_bytes(config.d_ff, config.d_model));
        }
    }
    total
}

impl OffloadedLowRankModel {
    /// Converts a freshly-initialized LowRank `OctonionTransformer` into a CPU-resident
    /// `OffloadedLowRankModel` and initializes a matching `CpuAdamW` optimizer.
    ///
    /// Takes ownership of `model` and drops it before returning, so no GPU master copy
    /// remains alive.
    pub fn from_transformer(
        model: crate::models::transformer::OctonionTransformer,
        config: OctonionTransformerConfig,
        lowrank_rank: usize,
        vram_budget_bytes: usize,
        beta_2: f32,
        weight_decay: f64,
        exclude_weight_decay: bool,
    ) -> Result<(Self, CpuAdamW), OffloadError> {
        let min_budget = min_block_vram_budget_bytes(&config, lowrank_rank);
        if vram_budget_bytes < min_budget {
            return Err(OffloadError::InvalidConfig(format!(
                "LowRank VRAM budget ({vram_budget_bytes} bytes) is smaller than the minimum needed for one block ({min_budget} bytes)"
            )));
        }

        let mut optimizer = CpuAdamW::new(CpuAdamWConfig {
            beta_1: 0.9,
            beta_2,
            epsilon: 1e-5,
        });
        let wd_for = |name: &str| {
            if should_exclude_wd(name, exclude_weight_decay) {
                0.0
            } else {
                weight_decay as f32
            }
        };

        let mut factors = GpuFactorCache::new(vram_budget_bytes);
        let mut next_factor_id = 1_u64;
        let mut insert_lr = |prefix: &str,
                             lr: &crate::layers::lowrank_module::LowRankLinearModule,
                             opt: &mut CpuAdamW,
                             cache: &mut GpuFactorCache|
         -> Result<OffloadedLowRankIds, OffloadError> {
            let a_host = host_factor_from_gpu(&lr.a)?;
            let b_host = host_factor_from_gpu(&lr.b)?;
            let a_shape = a_host.shape().to_vec();
            let b_shape = b_host.shape().to_vec();
            let a_id = FactorId(next_factor_id);
            next_factor_id += 1;
            let b_id = FactorId(next_factor_id);
            next_factor_id += 1;
            cache.insert_host(a_id, a_host)?;
            cache.insert_host(b_id, b_host)?;
            let a_name = format!("{prefix}.a");
            let b_name = format!("{prefix}.b");
            let a_opt_idx = opt.register_param(&a_name, a_shape, wd_for(&a_name));
            let b_opt_idx = opt.register_param(&b_name, b_shape, wd_for(&b_name));
            Ok(OffloadedLowRankIds {
                a_id,
                b_id,
                in_features: lr.in_features,
                out_features: lr.out_features,
                rank: lr.rank,
                a_opt_idx,
                b_opt_idx,
            })
        };

        let token_embedding = cpu_param_from_gpu_2d(&model.token_embedding.weight)?;
        let token_embedding_opt_idx = optimizer.register_param(
            "token_embedding.weight",
            token_embedding.shape.clone(),
            wd_for("token_embedding.weight"),
        );

        let position_embedding = cpu_param_from_gpu_2d(&model.position_embedding.weight)?;
        let position_embedding_opt_idx = optimizer.register_param(
            "position_embedding.weight",
            position_embedding.shape.clone(),
            wd_for("position_embedding.weight"),
        );

        let mut blocks = Vec::with_capacity(model.blocks.len());
        for (layer, block) in model.blocks.iter().enumerate() {
            let attention_norm = cpu_param_from_gpu_1d(&block.attention_norm.gamma)?;
            let an_name = format!("blocks.{layer}.attention_norm.gamma");
            let attention_norm_opt_idx =
                optimizer.register_param(&an_name, attention_norm.shape.clone(), wd_for(&an_name));

            let qkv_lr = block.qkv_projection.lowrank.as_ref().ok_or_else(|| {
                OffloadError::InvalidConfig("model block qkv_projection is not LowRank".to_owned())
            })?;
            let qkv_projection = insert_lr(
                &format!("blocks.{layer}.qkv_projection"),
                qkv_lr,
                &mut optimizer,
                &mut factors,
            )?;

            let attn_lr = block.attention_output.lowrank.as_ref().ok_or_else(|| {
                OffloadError::InvalidConfig("model block attention_output is not LowRank".to_owned())
            })?;
            let attention_output = insert_lr(
                &format!("blocks.{layer}.attention_output"),
                attn_lr,
                &mut optimizer,
                &mut factors,
            )?;

            let ffn_norm = cpu_param_from_gpu_1d(&block.ffn_norm.gamma)?;
            let fn_name = format!("blocks.{layer}.ffn_norm.gamma");
            let ffn_norm_opt_idx =
                optimizer.register_param(&fn_name, ffn_norm.shape.clone(), wd_for(&fn_name));

            let expand_lr = block.ffn_expand.lowrank.as_ref().ok_or_else(|| {
                OffloadError::InvalidConfig("model block ffn_expand is not LowRank".to_owned())
            })?;
            let ffn_expand = insert_lr(
                &format!("blocks.{layer}.ffn_expand"),
                expand_lr,
                &mut optimizer,
                &mut factors,
            )?;

            let contract_lr = block.ffn_contract.lowrank.as_ref().ok_or_else(|| {
                OffloadError::InvalidConfig("model block ffn_contract is not LowRank".to_owned())
            })?;
            let ffn_contract = insert_lr(
                &format!("blocks.{layer}.ffn_contract"),
                contract_lr,
                &mut optimizer,
                &mut factors,
            )?;

            let moe_router = if let Some(router) = &block.moe_router {
                let rw = cpu_param_from_gpu_2d(&router.weight)?;
                let rw_name = format!("blocks.{layer}.moe_router.weight");
                let rw_idx =
                    optimizer.register_param(&rw_name, rw.shape.clone(), wd_for(&rw_name));
                let bias = router.bias.as_ref().ok_or_else(|| {
                    OffloadError::InvalidConfig("MoE router is missing bias".to_owned())
                })?;
                let rb = cpu_param_from_gpu_1d(bias)?;
                let rb_name = format!("blocks.{layer}.moe_router.bias");
                let rb_idx =
                    optimizer.register_param(&rb_name, rb.shape.clone(), wd_for(&rb_name));
                Some((rw, rw_idx, rb, rb_idx))
            } else {
                None
            };

            if !block.moe_extra_experts.is_empty() {
                return Err(OffloadError::InvalidConfig(
                    "LowRank CPU offload currently supports dense FFN only; disable --moe".to_owned(),
                ));
            }

            blocks.push(OffloadedBlockMeta {
                attention_norm,
                attention_norm_opt_idx,
                qkv_projection,
                attention_output,
                ffn_norm,
                ffn_norm_opt_idx,
                ffn_expand,
                ffn_contract,
                moe_router,
                moe_extra_experts: Vec::new(),
            });
        }

        let final_norm = cpu_param_from_gpu_1d(&model.final_norm.gamma)?;
        let final_norm_opt_idx = optimizer.register_param(
            "final_norm.gamma",
            final_norm.shape.clone(),
            wd_for("final_norm.gamma"),
        );

        let lm_head = if let Some(head) = &model.lm_head {
            let w = cpu_param_from_gpu_2d(&head.weight)?;
            let idx = optimizer.register_param("lm_head.weight", w.shape.clone(), wd_for("lm_head.weight"));
            Some((w, idx))
        } else {
            None
        };

        // Explicitly drop the GPU model before returning so only CPU copies remain.
        drop(model);

        Ok((
            Self {
                config,
                lowrank_rank,
                token_embedding,
                token_embedding_opt_idx,
                position_embedding,
                position_embedding_opt_idx,
                final_norm,
                final_norm_opt_idx,
                lm_head,
                blocks,
                factors,
                eager_evict_after_block: false,
                cuda: None,
            },
            optimizer,
        ))
    }

    /// Initializes a LowRank Transformer **directly in CPU RAM** (never allocating
    /// the whole model on the GPU at once). Uses the CUDA device RNG only one tensor
    /// at a time for deterministic parity with `OctonionTransformer::new_with_matrix_kernel`.
    pub fn new_initialized(
        config: OctonionTransformerConfig,
        lowrank_rank: usize,
        device: &Device,
        vram_budget_bytes: usize,
        beta_2: f32,
        weight_decay: f64,
        exclude_weight_decay: bool,
    ) -> Result<(Self, CpuAdamW), OffloadError> {
        config
            .validate()
            .map_err(|e| OffloadError::InvalidConfig(e.to_string()))?;
        if config.moe_enabled {
            return Err(OffloadError::InvalidConfig(
                "LowRank CPU offload currently supports dense FFN only; disable --moe".to_owned(),
            ));
        }
        let min_budget = min_block_vram_budget_bytes(&config, lowrank_rank);
        if vram_budget_bytes < min_budget {
            return Err(OffloadError::InvalidConfig(format!(
                "LowRank VRAM budget ({vram_budget_bytes} bytes) is smaller than the minimum needed for one block ({min_budget} bytes)"
            )));
        }

        let mut optimizer = CpuAdamW::new(CpuAdamWConfig {
            beta_1: 0.9,
            beta_2,
            epsilon: 1e-5,
        });
        let wd_for = |name: &str| {
            if should_exclude_wd(name, exclude_weight_decay) {
                0.0
            } else {
                weight_decay as f32
            }
        };

        let init_normal_2d = |rows: usize, cols: usize, std: f64| -> Result<Vec<f32>, OffloadError> {
            let p: Param<Tensor<2>> = Initializer::Normal { mean: 0.0, std }.init([rows, cols], device);
            let vals = read_tensor_vec(p.val())?;
            Ok(vals)
        };

        let token_vals = init_normal_2d(config.vocab_size, config.d_model, 0.02)?;
        let token_embedding = CpuTensor::new(vec![config.vocab_size, config.d_model], token_vals)?;
        let token_embedding_opt_idx = optimizer.register_param(
            "token_embedding.weight",
            token_embedding.shape.clone(),
            wd_for("token_embedding.weight"),
        );

        let pos_vals = init_normal_2d(config.seq_len, config.d_model, 0.02)?;
        let position_embedding = CpuTensor::new(vec![config.seq_len, config.d_model], pos_vals)?;
        let position_embedding_opt_idx = optimizer.register_param(
            "position_embedding.weight",
            position_embedding.shape.clone(),
            wd_for("position_embedding.weight"),
        );

        let mut factors = GpuFactorCache::new(vram_budget_bytes);
        let mut next_factor_id = 1_u64;
        let mut make_lr = |prefix: &str,
                           in_f: usize,
                           out_f: usize,
                           opt: &mut CpuAdamW,
                           cache: &mut GpuFactorCache|
         -> Result<OffloadedLowRankIds, OffloadError> {
            let a_vals = init_normal_2d(lowrank_rank, in_f, 1.0 / (in_f as f64).sqrt())?;
            let b_vals = init_normal_2d(out_f, lowrank_rank, 1.0 / (lowrank_rank as f64).sqrt())?;
            let a_id = FactorId(next_factor_id);
            next_factor_id += 1;
            let b_id = FactorId(next_factor_id);
            next_factor_id += 1;
            cache.insert_host(a_id, HostFactor::new(lowrank_rank, in_f, a_vals)?)?;
            cache.insert_host(b_id, HostFactor::new(out_f, lowrank_rank, b_vals)?)?;
            let a_name = format!("{prefix}.a");
            let b_name = format!("{prefix}.b");
            let a_opt_idx = opt.register_param(&a_name, vec![lowrank_rank, in_f], wd_for(&a_name));
            let b_opt_idx = opt.register_param(&b_name, vec![out_f, lowrank_rank], wd_for(&b_name));
            Ok(OffloadedLowRankIds {
                a_id,
                b_id,
                in_features: in_f,
                out_features: out_f,
                rank: lowrank_rank,
                a_opt_idx,
                b_opt_idx,
            })
        };

        let mut blocks = Vec::with_capacity(config.n_layers);
        for layer in 0..config.n_layers {
            let attention_norm = CpuTensor::new(vec![config.d_model], vec![1.0; config.d_model])?;
            let an_name = format!("blocks.{layer}.attention_norm.gamma");
            let attention_norm_opt_idx =
                optimizer.register_param(&an_name, attention_norm.shape.clone(), wd_for(&an_name));

            let qkv_projection = make_lr(
                &format!("blocks.{layer}.qkv_projection"),
                config.d_model,
                config.d_model * 3,
                &mut optimizer,
                &mut factors,
            )?;
            let attention_output = make_lr(
                &format!("blocks.{layer}.attention_output"),
                config.d_model,
                config.d_model,
                &mut optimizer,
                &mut factors,
            )?;

            let ffn_norm = CpuTensor::new(vec![config.d_model], vec![1.0; config.d_model])?;
            let fn_name = format!("blocks.{layer}.ffn_norm.gamma");
            let ffn_norm_opt_idx =
                optimizer.register_param(&fn_name, ffn_norm.shape.clone(), wd_for(&fn_name));

            let ffn_expand = make_lr(
                &format!("blocks.{layer}.ffn_expand"),
                config.d_model,
                config.d_ff,
                &mut optimizer,
                &mut factors,
            )?;
            let ffn_contract = make_lr(
                &format!("blocks.{layer}.ffn_contract"),
                config.d_ff,
                config.d_model,
                &mut optimizer,
                &mut factors,
            )?;

            blocks.push(OffloadedBlockMeta {
                attention_norm,
                attention_norm_opt_idx,
                qkv_projection,
                attention_output,
                ffn_norm,
                ffn_norm_opt_idx,
                ffn_expand,
                ffn_contract,
                moe_router: None,
                moe_extra_experts: Vec::new(),
            });
        }

        let final_norm = CpuTensor::new(vec![config.d_model], vec![1.0; config.d_model])?;
        let final_norm_opt_idx = optimizer.register_param(
            "final_norm.gamma",
            final_norm.shape.clone(),
            wd_for("final_norm.gamma"),
        );

        let lm_head = if config.tie_weights {
            None
        } else {
            let head_vals = init_normal_2d(config.d_model, config.vocab_size, 0.02)?;
            let head = CpuTensor::new(vec![config.d_model, config.vocab_size], head_vals)?;
            let idx = optimizer.register_param(
                "lm_head.weight",
                head.shape.clone(),
                wd_for("lm_head.weight"),
            );
            Some((head, idx))
        };

        Ok((
            Self {
                config,
                lowrank_rank,
                token_embedding,
                token_embedding_opt_idx,
                position_embedding,
                position_embedding_opt_idx,
                final_norm,
                final_norm_opt_idx,
                lm_head,
                blocks,
                factors,
                eager_evict_after_block: false,
                cuda: None,
            },
            optimizer,
        ))
    }

    /// Lazily initializes the dedicated CUDA transfer stream and pinned double-buffer pools.
    pub fn ensure_cuda_context(&mut self) -> Result<&mut OffloadCudaContext, OffloadError> {
        if self.cuda.is_none() {
            let profile = OffloadProfile::from_env();
            self.cuda = Some(OffloadCudaContext::new(profile)?);
        }
        Ok(self.cuda.as_mut().expect("cuda context initialized"))
    }

    pub fn offload_profile(&self) -> Option<&OffloadProfile> {
        self.cuda.as_ref().map(|c| &c.profile)
    }

    pub fn set_profiling(&mut self, enabled: bool) -> Result<(), OffloadError> {
        let cuda = OffloadCudaContext::new(OffloadProfile::new(enabled))?;
        self.cuda = Some(cuda);
        Ok(())
    }

    pub fn host_parameter_bytes(&self) -> usize {
        let mut total = self.token_embedding.byte_len()
            + self.position_embedding.byte_len()
            + self.final_norm.byte_len()
            + self.factors.host_bytes();
        if let Some((h, _)) = &self.lm_head {
            total += h.byte_len();
        }
        for b in &self.blocks {
            total += b.attention_norm.byte_len() + b.ffn_norm.byte_len();
            if let Some((rw, _, rb, _)) = &b.moe_router {
                total += rw.byte_len() + rb.byte_len();
            }
        }
        total
    }

    pub fn all_parameters_finite(&self) -> bool {
        let check = |s: &[f32]| s.iter().all(|v| v.is_finite());
        if !check(&self.token_embedding.values)
            || !check(&self.position_embedding.values)
            || !check(&self.final_norm.values)
        {
            return false;
        }
        if let Some((h, _)) = &self.lm_head {
            if !check(&h.values) {
                return false;
            }
        }
        for b in &self.blocks {
            if !check(&b.attention_norm.values) || !check(&b.ffn_norm.values) {
                return false;
            }
            if let Some((rw, _, rb, _)) = &b.moe_router {
                if !check(&rw.values) || !check(&rb.values) {
                    return false;
                }
            }
        }
        for id in self.factors.residency.factor_ids() {
            let Ok(h) = self.factors.residency.host_factor(id) else {
                return false;
            };
            if !check(h.values()) {
                return false;
            }
        }
        true
    }

    /// Runs one Transformer block forward pass given GPU-resident factor handles.
    fn run_block_forward(
        &self,
        block_idx: usize,
        hidden: Tensor<3>,
        causal_mask: &Tensor<3, burn::tensor::Bool>,
        attn_gamma: Tensor<1>,
        ffn_gamma: Tensor<1>,
        qkv_a: Tensor<2>,
        qkv_b: Tensor<2>,
        out_a: Tensor<2>,
        out_b: Tensor<2>,
        exp_a: Tensor<2>,
        exp_b: Tensor<2>,
        con_a: Tensor<2>,
        con_b: Tensor<2>,
        _block_meta_marker: usize,
    ) -> Tensor<3> {
        let _ = block_idx;
        let _ = _block_meta_marker;
        let [batch, seq_len, d_model] = hidden.dims();
        let n_heads = self.config.n_heads;
        let head_dim = d_model / n_heads;

        let normalized = rms_norm_forward(hidden.clone(), attn_gamma, 1e-6);
        let qkv = lowrank_forward(normalized.reshape([batch * seq_len, d_model]), qkv_a, qkv_b)
            .reshape([batch, seq_len, 3 * d_model]);

        let query = qkv
            .clone()
            .slice([0..batch, 0..seq_len, 0..d_model])
            .reshape([batch, seq_len, n_heads, head_dim])
            .swap_dims(1, 2);
        let key = qkv
            .clone()
            .slice([0..batch, 0..seq_len, d_model..2 * d_model])
            .reshape([batch, seq_len, n_heads, head_dim])
            .swap_dims(1, 2);
        let value = qkv
            .slice([0..batch, 0..seq_len, 2 * d_model..3 * d_model])
            .reshape([batch, seq_len, n_heads, head_dim])
            .swap_dims(1, 2);

        let scores = query
            .matmul(key.transpose())
            .div_scalar((head_dim as f32).sqrt());
        let mask = causal_mask.clone().reshape([batch, 1, seq_len, seq_len]);
        let attention = softmax(scores.mask_fill(mask, -1.0e4), 3).matmul(value);
        let attention = attention
            .swap_dims(1, 2)
            .reshape([batch * seq_len, d_model]);
        let attention = lowrank_forward(attention, out_a, out_b).reshape([batch, seq_len, d_model]);
        let hidden = hidden + attention;

        let normalized = rms_norm_forward(hidden.clone(), ffn_gamma, 1e-6);
        let flat = normalized.reshape([batch * seq_len, d_model]);
        let expanded = lowrank_forward(flat, exp_a, exp_b);
        let activated = Gelu::new().forward(expanded);
        let contracted = lowrank_forward(activated, con_a, con_b);
        hidden + contracted.reshape([batch, seq_len, d_model])
    }

    fn admit_block_factors(
        &mut self,
        layer: usize,
        device: &Device,
    ) -> Result<[Tensor<2>; 8], OffloadError> {
        let meta = self.blocks[layer].clone();
        let qkv_a = self.factors.admit_and_pin(meta.qkv_projection.a_id, device)?;
        let qkv_b = self.factors.admit_and_pin(meta.qkv_projection.b_id, device)?;
        let out_a = self.factors.admit_and_pin(meta.attention_output.a_id, device)?;
        let out_b = self.factors.admit_and_pin(meta.attention_output.b_id, device)?;
        let exp_a = self.factors.admit_and_pin(meta.ffn_expand.a_id, device)?;
        let exp_b = self.factors.admit_and_pin(meta.ffn_expand.b_id, device)?;
        let con_a = self.factors.admit_and_pin(meta.ffn_contract.a_id, device)?;
        let con_b = self.factors.admit_and_pin(meta.ffn_contract.b_id, device)?;
        Ok([qkv_a, qkv_b, out_a, out_b, exp_a, exp_b, con_a, con_b])
    }

    fn admit_block_factors_async(
        &mut self,
        layer: usize,
        device: &Device,
    ) -> Result<[Tensor<2>; 8], OffloadError> {
        let meta = &self.blocks[layer];
        let ids = [
            meta.qkv_projection.a_id,
            meta.qkv_projection.b_id,
            meta.attention_output.a_id,
            meta.attention_output.b_id,
            meta.ffn_expand.a_id,
            meta.ffn_expand.b_id,
            meta.ffn_contract.a_id,
            meta.ffn_contract.b_id,
        ];
        let mut cuda = match self.cuda.take() {
            Some(c) => c,
            None => OffloadCudaContext::new(OffloadProfile::from_env())?,
        };
        let res = (|| {
            let qkv_a = self.factors.admit_and_pin_async(ids[0], device, &mut cuda)?;
            let qkv_b = self.factors.admit_and_pin_async(ids[1], device, &mut cuda)?;
            let out_a = self.factors.admit_and_pin_async(ids[2], device, &mut cuda)?;
            let out_b = self.factors.admit_and_pin_async(ids[3], device, &mut cuda)?;
            let exp_a = self.factors.admit_and_pin_async(ids[4], device, &mut cuda)?;
            let exp_b = self.factors.admit_and_pin_async(ids[5], device, &mut cuda)?;
            let con_a = self.factors.admit_and_pin_async(ids[6], device, &mut cuda)?;
            let con_b = self.factors.admit_and_pin_async(ids[7], device, &mut cuda)?;
            Ok([qkv_a, qkv_b, out_a, out_b, exp_a, exp_b, con_a, con_b])
        })();
        self.cuda = Some(cuda);
        res
    }

    fn unpin_block_factors(&mut self, layer: usize) -> Result<(), OffloadError> {
        let meta = &self.blocks[layer];
        let ids = [
            meta.qkv_projection.a_id,
            meta.qkv_projection.b_id,
            meta.attention_output.a_id,
            meta.attention_output.b_id,
            meta.ffn_expand.a_id,
            meta.ffn_expand.b_id,
            meta.ffn_contract.a_id,
            meta.ffn_contract.b_id,
        ];
        for id in ids {
            self.factors.unpin(id)?;
            if self.eager_evict_after_block {
                self.factors.evict(id)?;
            }
        }
        Ok(())
    }

    /// No-grad forward pass (for validation/inference) paging one block's factors at a time.
    pub fn forward_eval(
        &mut self,
        token_ids: Tensor<2, Int>,
        device: &Device,
    ) -> Result<Tensor<3>, OffloadError> {
        let [batch, seq_len] = token_ids.dims();
        if batch == 0 || seq_len == 0 || seq_len > self.config.seq_len {
            return Err(OffloadError::InvalidConfig(
                "batch must be nonempty and seq_len <= configured maximum".to_owned(),
            ));
        }

        let pos_ids = Tensor::<1, Int>::arange(0..seq_len as i64, device)
            .reshape([1, seq_len])
            .repeat_dim(0, batch);
        let tok_w = self.token_embedding.to_tensor_2d(device)?;
        let pos_w = self.position_embedding.to_tensor_2d(device)?;
        let mut hidden = (tensor_embedding(tok_w, token_ids) + tensor_embedding(pos_w, pos_ids)).detach();
        let causal_mask = generate_autoregressive_mask(batch, seq_len, device);

        for layer in 0..self.blocks.len() {
            let attn_g = self.blocks[layer].attention_norm.to_tensor_1d(device)?;
            let ffn_g = self.blocks[layer].ffn_norm.to_tensor_1d(device)?;
            let [qkv_a, qkv_b, out_a, out_b, exp_a, exp_b, con_a, con_b] =
                self.admit_block_factors(layer, device)?;
            hidden = self
                .run_block_forward(
                    layer,
                    hidden,
                    &causal_mask,
                    attn_g,
                    ffn_g,
                    qkv_a,
                    qkv_b,
                    out_a,
                    out_b,
                    exp_a,
                    exp_b,
                    con_a,
                    con_b,
                    layer,
                )
                .detach();
            self.unpin_block_factors(layer)?;
        }

        let final_g = self.final_norm.to_tensor_1d(device)?;
        let norm_out = rms_norm_forward(hidden, final_g, 1e-6);
        let logits = if let Some((head, _)) = &self.lm_head {
            let w = head.to_tensor_2d(device)?;
            norm_out
                .reshape([batch * seq_len, self.config.d_model])
                .matmul(w)
                .reshape([batch, seq_len, self.config.vocab_size])
        } else {
            let tok_w = self.token_embedding.to_tensor_2d(device)?;
            norm_out
                .reshape([batch * seq_len, self.config.d_model])
                .matmul(tok_w.transpose())
                .reshape([batch, seq_len, self.config.vocab_size])
        };
        Ok(logits.detach())
    }

    pub fn next_token_loss(
        &self,
        logits: Tensor<3>,
        token_ids: Tensor<2, Int>,
        device: &Device,
    ) -> Result<Tensor<1>, OffloadError> {
        let [batch, seq_len, vocab_size] = logits.dims();
        let predictions = logits
            .slice([0..batch, 0..seq_len - 1, 0..vocab_size])
            .reshape([batch * (seq_len - 1), vocab_size]);
        let targets = token_ids
            .slice([0..batch, 1..seq_len])
            .reshape([batch * (seq_len - 1)]);
        Ok(CrossEntropyLoss::new(Some(self.config.pad_token_id), device)
            .forward(predictions, targets))
    }

    /// Runs a full forward + reverse-mode checkpointed backward pass.
    ///
    /// - Only block input activations `h_l` are retained between forward and backward,
    ///   and they are stored in CPU RAM (never all in VRAM).
    /// - During backward, only ONE block's autograd graph and its active LowRank factors
    ///   reside in VRAM at a time.
    /// - All gradients are transferred back to CPU RAM and accumulated into `optimizer`.
    ///   Calling this multiple times before `apply_optimizer_step` performs exact
    ///   gradient accumulation!
    pub fn forward_backward_step(
        &mut self,
        token_ids: Tensor<2, Int>,
        device: &Device,
        optimizer: &mut CpuAdamW,
    ) -> Result<OffloadStepOutput, OffloadError> {
        let [batch, seq_len] = token_ids.dims();
        if batch == 0 || seq_len < 2 || seq_len > self.config.seq_len {
            return Err(OffloadError::InvalidConfig(
                "invalid batch/sequence dimensions for offload training step".to_owned(),
            ));
        }
        let n_layers = self.blocks.len();
        let d_model = self.config.d_model;
        self.ensure_cuda_context()?;
        let forward_started = Instant::now();

        let pos_ids = Tensor::<1, Int>::arange(0..seq_len as i64, device)
            .reshape([1, seq_len])
            .repeat_dim(0, batch);
        // Step-scoped detached embedding tensors: uploaded ONCE via async pinned H2D
        // and reused across forward, tied head backward, and embedding backward.
        let (tok_w_detached, pos_w_detached) = {
            let cuda = self.cuda.as_mut().expect("cuda initialized");
            let tw = cuda.upload_f32_async(
                &self.token_embedding.values,
                [self.token_embedding.shape[0], self.token_embedding.shape[1]],
                device,
            )?;
            let pw = cuda.upload_f32_async(
                &self.position_embedding.values,
                [
                    self.position_embedding.shape[0],
                    self.position_embedding.shape[1],
                ],
                device,
            )?;
            (tw, pw)
        };
        let mut hidden = (tensor_embedding(tok_w_detached.clone(), token_ids.clone())
            + tensor_embedding(pos_w_detached.clone(), pos_ids.clone()))
        .detach();
        let causal_mask = generate_autoregressive_mask(batch, seq_len, device);

        // Save only block input activations (activation checkpointing).
        // By default, stream checkpoints to CPU RAM asynchronously. With
        // `OCTOX_OFFLOAD_GPU_CKPT=1`, keep detached `h_in` tensors on GPU to avoid
        // large PCIe roundtrips when VRAM headroom permits.
        let gpu_ckpt = matches!(
            std::env::var("OCTOX_OFFLOAD_GPU_CKPT").as_deref(),
            Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
        );
        let mut pending_checkpoints: Vec<PendingD2H> = Vec::new();
        let mut checkpoints_gpu: Vec<Tensor<3>> = Vec::new();
        if gpu_ckpt {
            checkpoints_gpu.reserve(n_layers);
        } else {
            pending_checkpoints.reserve(n_layers);
        }
        for layer in 0..n_layers {
            if gpu_ckpt {
                checkpoints_gpu.push(hidden.clone().detach());
            } else {
                let cuda = self.cuda.as_mut().expect("cuda initialized");
                pending_checkpoints.push(enqueue_d2h_t3(cuda, hidden.clone())?);
            }
            let (attn_g, ffn_g) = {
                let cuda = self.cuda.as_mut().expect("cuda initialized");
                let ag = cuda.upload_f32_async(
                    &self.blocks[layer].attention_norm.values,
                    [self.blocks[layer].attention_norm.shape[0]],
                    device,
                )?;
                let fg = cuda.upload_f32_async(
                    &self.blocks[layer].ffn_norm.values,
                    [self.blocks[layer].ffn_norm.shape[0]],
                    device,
                )?;
                (ag, fg)
            };
            let [qkv_a, qkv_b, out_a, out_b, exp_a, exp_b, con_a, con_b] =
                self.admit_block_factors_async(layer, device)?;
            hidden = self
                .run_block_forward(
                    layer,
                    hidden,
                    &causal_mask,
                    attn_g,
                    ffn_g,
                    qkv_a,
                    qkv_b,
                    out_a,
                    out_b,
                    exp_a,
                    exp_b,
                    con_a,
                    con_b,
                    layer,
                )
                .detach();
            self.unpin_block_factors(layer)?;
        }
        // Keep `h_last` on GPU directly — eliminates the useless GPU->CPU->GPU roundtrip!
        let h_var = hidden.detach().require_grad();
        let forward_seconds = forward_started.elapsed().as_secs_f64();

        // === Phase 2: Reverse-mode checkpointed backward ===
        let backward_started = Instant::now();
        let mut missing_grads = 0usize;

        // 2a. Head backward (final_norm + lm_head / tied token_embedding + loss)
        let prof_on = self.cuda.as_ref().is_some_and(|c| c.profile.enabled);
        let t_head_bwd = if prof_on { Some(Instant::now()) } else { None };
        let final_g_var = {
            let cuda = self.cuda.as_mut().expect("cuda initialized");
            cuda.upload_f32_async(&self.final_norm.values, [self.final_norm.shape[0]], device)?
                .require_grad()
        };
        let norm_out = rms_norm_forward(h_var.clone(), final_g_var.clone(), 1e-6);

        let (logits, head_w_var_opt, tied_tok_var_opt) = if let Some((head, _)) = &self.lm_head {
            let w_var = {
                let cuda = self.cuda.as_mut().expect("cuda initialized");
                cuda.upload_f32_async(&head.values, [head.shape[0], head.shape[1]], device)?
                    .require_grad()
            };
            let l = norm_out
                .reshape([batch * seq_len, d_model])
                .matmul(w_var.clone())
                .reshape([batch, seq_len, self.config.vocab_size]);
            (l, Some(w_var), None)
        } else {
            // Reuse step-scoped `tok_w_detached` — saves 64 MiB clone + H2D upload!
            let tok_var = tok_w_detached.clone().require_grad();
            let l = norm_out
                .reshape([batch * seq_len, d_model])
                .matmul(tok_var.clone().transpose())
                .reshape([batch, seq_len, self.config.vocab_size]);
            (l, None, Some(tok_var))
        };

        let loss = self.next_token_loss(logits, token_ids.clone(), device)?;
        let loss_for_val = loss.clone().detach();
        let head_grads = loss.backward();

        let fuse_tied_grad = !matches!(
            std::env::var("OCTOX_OFFLOAD_FUSE_TIED_GRAD").as_deref(),
            Ok("0") | Ok("false") | Ok("FALSE") | Ok("no")
        );

        // Enqueue head backward D2H transfers back-to-back asynchronously so DMA
        // overlaps across all head gradients.
        // Keep `grad_h_gpu` on GPU across the entire backward pass (saves 5x4 MiB D2H + 5x4 MiB H2D).
        // When `--tie-weights` is active and `fuse_tied_grad` is enabled, also keep `tok_grad_head_gpu`
        // on GPU and sum it with `tok_grad_emb` in `emb_bwd` (saves one 64 MiB D2H + CPU accumulate).
        let mut tok_grad_head_gpu: Option<Tensor<2>> = None;
        let (pending_loss, pending_final_g, pending_head_w, pending_tied_tok, mut grad_h_gpu) = {
            let cuda = self.cuda.as_mut().expect("cuda initialized");
            let p_loss = enqueue_d2h_t1(cuda, loss_for_val)?;
            let p_final_g = match final_g_var.grad(&head_grads) {
                Some(g) => Some(enqueue_d2h_t1(cuda, g)?),
                None => {
                    missing_grads += 1;
                    None
                }
            };
            let p_head_w = if let Some(w_var) = &head_w_var_opt {
                match w_var.grad(&head_grads) {
                    Some(g) => Some(enqueue_d2h_t2(cuda, g)?),
                    None => {
                        missing_grads += 1;
                        None
                    }
                }
            } else {
                None
            };
            let p_tied_tok = if let Some(tok_var) = &tied_tok_var_opt {
                match tok_var.grad(&head_grads) {
                    Some(g) if fuse_tied_grad => {
                        tok_grad_head_gpu = Some(g);
                        None
                    }
                    Some(g) => Some(enqueue_d2h_t2(cuda, g)?),
                    None => {
                        missing_grads += 1;
                        None
                    }
                }
            } else {
                None
            };
            let grad_h = match h_var.grad(&head_grads) {
                Some(g) => g,
                None => {
                    return Err(OffloadError::Tensor(
                        "head backward produced no gradient for final block output".to_owned(),
                    ));
                }
            };
            (p_loss, p_final_g, p_head_w, p_tied_tok, grad_h)
        };

        let loss_value = {
            let cuda = self.cuda.as_mut().expect("cuda initialized");
            cuda.finish_d2h_with(pending_loss, |slice| {
                if slice.len() != 1 {
                    return Err(OffloadError::Tensor(format!(
                        "expected scalar tensor, got {} values",
                        slice.len()
                    )));
                }
                Ok(slice[0])
            })??
        };
        if let Some(p) = pending_final_g {
            let cuda = self.cuda.as_mut().expect("cuda initialized");
            cuda.finish_d2h_with(p, |slice| {
                optimizer.accumulate_grad(self.final_norm_opt_idx, slice)
            })??;
        }
        if let Some(p) = pending_head_w {
            let head_opt_idx = self.lm_head.as_ref().expect("lm_head exists").1;
            let cuda = self.cuda.as_mut().expect("cuda initialized");
            cuda.finish_d2h_with(p, |slice| optimizer.accumulate_grad(head_opt_idx, slice))??;
        }
        if let Some(p) = pending_tied_tok {
            let cuda = self.cuda.as_mut().expect("cuda initialized");
            cuda.finish_d2h_with(p, |slice| {
                optimizer.accumulate_grad(self.token_embedding_opt_idx, slice)
            })??;
        }
        drop(head_grads);
        drop(h_var);
        drop(final_g_var);
        drop(head_w_var_opt);
        drop(tied_tok_var_opt);

        // Drain any remaining forward activation checkpoint D2H events into CPU RAM
        // right before block backward begins reusing the D2H pinned buffer pool.
        let mut checkpoints_cpu: Vec<Vec<f32>> = Vec::with_capacity(pending_checkpoints.len());
        {
            let cuda = self.cuda.as_mut().expect("cuda initialized");
            if let Some(t0) = t_head_bwd {
                cuda.profile.head_bwd_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            if !pending_checkpoints.is_empty() {
                let t_ckpt = if cuda.profile.enabled {
                    Some(Instant::now())
                } else {
                    None
                };
                for pending in pending_checkpoints {
                    checkpoints_cpu.push(cuda.finish_d2h_vec(pending)?);
                }
                if let Some(t0) = t_ckpt {
                    cuda.profile.ckpt_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
        }

        // 2b. Per-block recomputation & backward in reverse order (L-1 ..= 0).
        for layer in (0..n_layers).rev() {
            let t_admit = if prof_on { Some(Instant::now()) } else { None };
            let meta = self.blocks[layer].clone();
            let (h_in_var, attn_g_var, ffn_g_var) = if gpu_ckpt {
                let h_in = checkpoints_gpu
                    .pop()
                    .expect("gpu checkpoint per layer")
                    .require_grad();
                let cuda = self.cuda.as_mut().expect("cuda initialized");
                let ag = cuda
                    .upload_f32_async(
                        &meta.attention_norm.values,
                        [meta.attention_norm.shape[0]],
                        device,
                    )?
                    .require_grad();
                let fg = cuda
                    .upload_f32_async(&meta.ffn_norm.values, [meta.ffn_norm.shape[0]], device)?
                    .require_grad();
                (h_in, ag, fg)
            } else {
                let h_in_cpu = checkpoints_cpu.pop().expect("checkpoint per layer");
                let cuda = self.cuda.as_mut().expect("cuda initialized");
                let h_in = cuda
                    .upload_f32_async(&h_in_cpu, [batch, seq_len, d_model], device)?
                    .require_grad();
                let ag = cuda
                    .upload_f32_async(
                        &meta.attention_norm.values,
                        [meta.attention_norm.shape[0]],
                        device,
                    )?
                    .require_grad();
                let fg = cuda
                    .upload_f32_async(&meta.ffn_norm.values, [meta.ffn_norm.shape[0]], device)?
                    .require_grad();
                (h_in, ag, fg)
            };
            let grad_h_tensor = grad_h_gpu;

            // Pin LowRank factors in GPU cache BEFORE creating autograd variables,
            // and keep them pinned until `block_grads` is fully extracted and dropped.
            let [qkv_a_base, qkv_b_base, out_a_base, out_b_base, exp_a_base, exp_b_base, con_a_base, con_b_base] =
                self.admit_block_factors_async(layer, device)?;
            let qkv_a = qkv_a_base.require_grad();
            let qkv_b = qkv_b_base.require_grad();
            let out_a = out_a_base.require_grad();
            let out_b = out_b_base.require_grad();
            let exp_a = exp_a_base.require_grad();
            let exp_b = exp_b_base.require_grad();
            let con_a = con_a_base.require_grad();
            let con_b = con_b_base.require_grad();
            if let Some(t0) = t_admit {
                if let Some(cuda) = self.cuda.as_mut() {
                    cuda.profile.blk_admit_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
            let t_recomp = if prof_on { Some(Instant::now()) } else { None };

            let h_out = self.run_block_forward(
                layer,
                h_in_var.clone(),
                &causal_mask,
                attn_g_var.clone(),
                ffn_g_var.clone(),
                qkv_a.clone(),
                qkv_b.clone(),
                out_a.clone(),
                out_b.clone(),
                exp_a.clone(),
                exp_b.clone(),
                con_a.clone(),
                con_b.clone(),
                layer,
            );

            // Exact reverse-mode VJP: d/dtheta sum(h_out * grad_h)
            if let Some(t0) = t_recomp {
                if let Some(cuda) = self.cuda.as_mut() {
                    cuda.profile.blk_recomp_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }
            let t_bwd = if prof_on { Some(Instant::now()) } else { None };
            let surrogate = (h_out * grad_h_tensor).sum();
            let block_grads = surrogate.backward();
            if let Some(t0) = t_bwd {
                if let Some(cuda) = self.cuda.as_mut() {
                    cuda.profile.blk_bwd_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }

            // Enqueue all 11 block gradient D2H transfers back-to-back on the
            // dedicated non-blocking transfer stream (overlapped DMA!).
            let mut pending_1d: Vec<(usize, PendingD2H)> = Vec::with_capacity(2);
            let mut pending_2d: Vec<(usize, PendingD2H)> = Vec::with_capacity(8);
            grad_h_gpu = {
                let cuda = self.cuda.as_mut().expect("cuda initialized");
                for (var, opt_idx) in [
                    (&attn_g_var, meta.attention_norm_opt_idx),
                    (&ffn_g_var, meta.ffn_norm_opt_idx),
                ] {
                    if let Some(g) = var.grad(&block_grads) {
                        pending_1d.push((opt_idx, enqueue_d2h_t1(cuda, g)?));
                    } else {
                        missing_grads += 1;
                    }
                }
                for (var, opt_idx) in [
                    (&qkv_a, meta.qkv_projection.a_opt_idx),
                    (&qkv_b, meta.qkv_projection.b_opt_idx),
                    (&out_a, meta.attention_output.a_opt_idx),
                    (&out_b, meta.attention_output.b_opt_idx),
                    (&exp_a, meta.ffn_expand.a_opt_idx),
                    (&exp_b, meta.ffn_expand.b_opt_idx),
                    (&con_a, meta.ffn_contract.a_opt_idx),
                    (&con_b, meta.ffn_contract.b_opt_idx),
                ] {
                    if let Some(g) = var.grad(&block_grads) {
                        pending_2d.push((opt_idx, enqueue_d2h_t2(cuda, g)?));
                    } else {
                        missing_grads += 1;
                    }
                }
                if let Some(g) = h_in_var.grad(&block_grads) {
                    g
                } else {
                    return Err(OffloadError::Tensor(format!(
                        "block {layer} backward produced no gradient for block input"
                    )));
                }
            };

            // Accumulate directly from pinned host memory as each transfer event completes.
            {
                let cuda = self.cuda.as_mut().expect("cuda initialized");
                let t_wait = if prof_on { Some(Instant::now()) } else { None };
                for (opt_idx, pending) in pending_1d {
                    cuda.finish_d2h_with(pending, |slice| {
                        optimizer.accumulate_grad(opt_idx, slice)
                    })??;
                }
                for (opt_idx, pending) in pending_2d {
                    cuda.finish_d2h_with(pending, |slice| {
                        optimizer.accumulate_grad(opt_idx, slice)
                    })??;
                }
                if let Some(t0) = t_wait {
                    cuda.profile.blk_d2h_wait_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
            }

            // Explicitly destroy the block autograd graph BEFORE unpinning its factors.
            drop(block_grads);
            drop(qkv_a);
            drop(qkv_b);
            drop(out_a);
            drop(out_b);
            drop(exp_a);
            drop(exp_b);
            drop(con_a);
            drop(con_b);
            drop(attn_g_var);
            drop(ffn_g_var);
            drop(h_in_var);

            self.unpin_block_factors(layer)?;
        }

        // 2c. Embeddings backward (reuses step-scoped `tok_w_detached` and `pos_w_detached`!)
        let t_emb = if prof_on { Some(Instant::now()) } else { None };
        let tok_var = tok_w_detached.require_grad();
        let pos_var = pos_w_detached.require_grad();
        let emb_out =
            tensor_embedding(tok_var.clone(), token_ids) + tensor_embedding(pos_var.clone(), pos_ids);
        let emb_surrogate = (emb_out * grad_h_gpu).sum();
        let emb_grads = emb_surrogate.backward();

        let (p_tok_g, p_pos_g) = {
            let cuda = self.cuda.as_mut().expect("cuda initialized");
            let pt = match (tok_grad_head_gpu.take(), tok_var.grad(&emb_grads)) {
                (Some(head_g), Some(emb_g)) => Some(enqueue_d2h_t2(cuda, head_g + emb_g)?),
                (Some(head_g), None) => {
                    missing_grads += 1;
                    Some(enqueue_d2h_t2(cuda, head_g)?)
                }
                (None, Some(emb_g)) => Some(enqueue_d2h_t2(cuda, emb_g)?),
                (None, None) => {
                    missing_grads += 1;
                    None
                }
            };
            let pp = match pos_var.grad(&emb_grads) {
                Some(g) => Some(enqueue_d2h_t2(cuda, g)?),
                None => {
                    missing_grads += 1;
                    None
                }
            };
            (pt, pp)
        };
        {
            let cuda = self.cuda.as_mut().expect("cuda initialized");
            if let Some(p) = p_tok_g {
                cuda.finish_d2h_with(p, |slice| {
                    optimizer.accumulate_grad(self.token_embedding_opt_idx, slice)
                })??;
            }
            if let Some(p) = p_pos_g {
                cuda.finish_d2h_with(p, |slice| {
                    optimizer.accumulate_grad(self.position_embedding_opt_idx, slice)
                })??;
            }
            if let Some(t0) = t_emb {
                cuda.profile.emb_bwd_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            cuda.profile.steps += 1;
        }

        let backward_seconds = backward_started.elapsed().as_secs_f64();
        let active_experts_by_layer = vec![Vec::new(); n_layers];

        Ok(OffloadStepOutput {
            loss_value,
            forward_seconds,
            backward_seconds,
            active_experts_by_layer,
            missing_grads,
        })
    }

    /// Updates all master parameters in CPU RAM using `optimizer`, clears accumulated
    /// gradients, and invalidates all cached GPU factor copies so the next forward pass
    /// always uploads updated weights.
    pub fn apply_optimizer_step(
        &mut self,
        optimizer: &mut CpuAdamW,
        lr: f64,
    ) -> Result<(), OffloadError> {
        // Safety invariant: ensure all async transfers referencing prior weights/grads
        // have finished before mutating CPU master parameters or invalidating GPU cache.
        if let Some(cuda) = self.cuda.as_mut() {
            cuda.drain_transfers()?;
        }
        // Collect disjoint mutable references to all master parameters and dispatch
        // a single batched parallel+SIMD AdamW pass with fused gradient zeroing.
        let mut factor_opt_idx: HashMap<FactorId, usize> =
            HashMap::with_capacity(self.blocks.len() * 8);
        let mut updates: Vec<(usize, &mut [f32])> =
            Vec::with_capacity(4 + self.blocks.len() * 10);

        updates.push((
            self.token_embedding_opt_idx,
            &mut self.token_embedding.values,
        ));
        updates.push((
            self.position_embedding_opt_idx,
            &mut self.position_embedding.values,
        ));
        updates.push((self.final_norm_opt_idx, &mut self.final_norm.values));
        if let Some((head, idx)) = &mut self.lm_head {
            updates.push((*idx, &mut head.values));
        }
        for block in &mut self.blocks {
            updates.push((
                block.attention_norm_opt_idx,
                &mut block.attention_norm.values,
            ));
            updates.push((block.ffn_norm_opt_idx, &mut block.ffn_norm.values));
            for lr_ids in [
                block.qkv_projection,
                block.attention_output,
                block.ffn_expand,
                block.ffn_contract,
            ] {
                factor_opt_idx.insert(lr_ids.a_id, lr_ids.a_opt_idx);
                factor_opt_idx.insert(lr_ids.b_id, lr_ids.b_opt_idx);
            }
        }
        for (factor_id, factor) in self.factors.residency.host_factors_iter_mut() {
            let opt_idx = factor_opt_idx.get(factor_id).copied().ok_or_else(|| {
                OffloadError::InvalidParameter(format!(
                    "missing optimizer index for factor {}",
                    factor_id.0
                ))
            })?;
            updates.push((opt_idx, factor.values_mut()));
        }

        optimizer.step_params_batch(&mut updates, lr, true)?;
        self.factors.invalidate_all();
        Ok(())
    }

    /// Saves all CPU master parameters directly from RAM, completely independent of
    /// which factors happen to be resident in VRAM.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<(), OffloadError> {
        let file = std::fs::File::create(path)?;
        let mut w = std::io::BufWriter::new(file);
        w.write_all(OFFLOAD_MODEL_MAGIC)?;
        w.write_all(&(self.lowrank_rank as u64).to_le_bytes())?;
        w.write_all(&(self.blocks.len() as u64).to_le_bytes())?;
        w.write_all(&[u8::from(self.lm_head.is_some())])?;

        write_cpu_tensor(&mut w, &self.token_embedding)?;
        write_cpu_tensor(&mut w, &self.position_embedding)?;
        write_cpu_tensor(&mut w, &self.final_norm)?;
        if let Some((h, _)) = &self.lm_head {
            write_cpu_tensor(&mut w, h)?;
        }
        for b in &self.blocks {
            write_cpu_tensor(&mut w, &b.attention_norm)?;
            write_cpu_tensor(&mut w, &b.ffn_norm)?;
            for lr in [
                b.qkv_projection,
                b.attention_output,
                b.ffn_expand,
                b.ffn_contract,
            ] {
                let a = self.factors.residency.host_factor(lr.a_id)?;
                let b_fac = self.factors.residency.host_factor(lr.b_id)?;
                write_host_factor(&mut w, a)?;
                write_host_factor(&mut w, b_fac)?;
            }
        }
        w.flush()?;
        Ok(())
    }

    /// Loads all CPU master parameters directly into RAM without allocating the model on GPU.
    pub fn load_checkpoint(
        path: impl AsRef<Path>,
        config: OctonionTransformerConfig,
        lowrank_rank: usize,
        vram_budget_bytes: usize,
        optimizer: &CpuAdamW,
    ) -> Result<Self, OffloadError> {
        let min_budget = min_block_vram_budget_bytes(&config, lowrank_rank);
        if vram_budget_bytes < min_budget {
            return Err(OffloadError::InvalidConfig(format!(
                "LowRank VRAM budget ({vram_budget_bytes} bytes) is smaller than the minimum needed for one block ({min_budget} bytes)"
            )));
        }
        let file = std::fs::File::open(path)?;
        let mut r = std::io::BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != OFFLOAD_MODEL_MAGIC {
            return Err(OffloadError::Checkpoint(
                "invalid offloaded LowRank model checkpoint magic header".to_owned(),
            ));
        }
        let saved_rank = read_u64(&mut r)? as usize;
        if saved_rank != lowrank_rank {
            return Err(OffloadError::Checkpoint(format!(
                "checkpoint LowRank rank {saved_rank} does not match configured rank {lowrank_rank}"
            )));
        }
        let n_layers = read_u64(&mut r)? as usize;
        if n_layers != config.n_layers {
            return Err(OffloadError::Checkpoint(format!(
                "checkpoint layer count {n_layers} does not match configured layers {}",
                config.n_layers
            )));
        }
        let mut has_head_buf = [0u8; 1];
        r.read_exact(&mut has_head_buf)?;
        let has_head = has_head_buf[0] != 0;
        if has_head == config.tie_weights {
            return Err(OffloadError::Checkpoint(
                "checkpoint tie_weights setting does not match current configuration".to_owned(),
            ));
        }

        let find_opt_idx = |name: &str| -> Result<usize, OffloadError> {
            optimizer
                .params
                .iter()
                .position(|p| p.name == name)
                .ok_or_else(|| {
                    OffloadError::Checkpoint(format!(
                        "optimizer checkpoint is missing parameter state for '{name}'"
                    ))
                })
        };

        let token_embedding = read_cpu_tensor(&mut r)?;
        let token_embedding_opt_idx = find_opt_idx("token_embedding.weight")?;
        let position_embedding = read_cpu_tensor(&mut r)?;
        let position_embedding_opt_idx = find_opt_idx("position_embedding.weight")?;
        let final_norm = read_cpu_tensor(&mut r)?;
        let final_norm_opt_idx = find_opt_idx("final_norm.gamma")?;
        let lm_head = if has_head {
            let h = read_cpu_tensor(&mut r)?;
            let idx = find_opt_idx("lm_head.weight")?;
            Some((h, idx))
        } else {
            None
        };

        let mut factors = GpuFactorCache::new(vram_budget_bytes);
        let mut next_factor_id = 1_u64;
        let mut blocks = Vec::with_capacity(n_layers);
        for layer in 0..n_layers {
            let attention_norm = read_cpu_tensor(&mut r)?;
            let attention_norm_opt_idx =
                find_opt_idx(&format!("blocks.{layer}.attention_norm.gamma"))?;
            let ffn_norm = read_cpu_tensor(&mut r)?;
            let ffn_norm_opt_idx = find_opt_idx(&format!("blocks.{layer}.ffn_norm.gamma"))?;

            let mut read_lr = |proj: &str,
                               in_f: usize,
                               out_f: usize|
             -> Result<OffloadedLowRankIds, OffloadError> {
                let a = read_host_factor(&mut r)?;
                let b = read_host_factor(&mut r)?;
                if a.shape() != [lowrank_rank, in_f] || b.shape() != [out_f, lowrank_rank] {
                    return Err(OffloadError::Checkpoint(format!(
                        "shape mismatch for blocks.{layer}.{proj}"
                    )));
                }
                let a_id = FactorId(next_factor_id);
                next_factor_id += 1;
                let b_id = FactorId(next_factor_id);
                next_factor_id += 1;
                factors.insert_host(a_id, a)?;
                factors.insert_host(b_id, b)?;
                let a_opt_idx = find_opt_idx(&format!("blocks.{layer}.{proj}.a"))?;
                let b_opt_idx = find_opt_idx(&format!("blocks.{layer}.{proj}.b"))?;
                Ok(OffloadedLowRankIds {
                    a_id,
                    b_id,
                    in_features: in_f,
                    out_features: out_f,
                    rank: lowrank_rank,
                    a_opt_idx,
                    b_opt_idx,
                })
            };

            let qkv_projection =
                read_lr("qkv_projection", config.d_model, config.d_model * 3)?;
            let attention_output =
                read_lr("attention_output", config.d_model, config.d_model)?;
            let ffn_expand = read_lr("ffn_expand", config.d_model, config.d_ff)?;
            let ffn_contract = read_lr("ffn_contract", config.d_ff, config.d_model)?;

            blocks.push(OffloadedBlockMeta {
                attention_norm,
                attention_norm_opt_idx,
                qkv_projection,
                attention_output,
                ffn_norm,
                ffn_norm_opt_idx,
                ffn_expand,
                ffn_contract,
                moe_router: None,
                moe_extra_experts: Vec::new(),
            });
        }

        Ok(Self {
            config,
            lowrank_rank,
            token_embedding,
            token_embedding_opt_idx,
            position_embedding,
            position_embedding_opt_idx,
            final_norm,
            final_norm_opt_idx,
            lm_head,
            blocks,
            factors,
            eager_evict_after_block: false,
            cuda: None,
        })
    }
}

fn write_cpu_tensor(w: &mut impl Write, t: &CpuTensor) -> std::io::Result<()> {
    w.write_all(&(t.shape.len() as u32).to_le_bytes())?;
    for &dim in &t.shape {
        w.write_all(&(dim as u64).to_le_bytes())?;
    }
    w.write_all(&(t.values.len() as u64).to_le_bytes())?;
    write_f32_slice(w, &t.values)
}

fn read_cpu_tensor(r: &mut impl Read) -> Result<CpuTensor, OffloadError> {
    let rank = read_u32(r)? as usize;
    let mut shape = Vec::with_capacity(rank);
    for _ in 0..rank {
        shape.push(read_u64(r)? as usize);
    }
    let len = read_u64(r)? as usize;
    let values = read_f32_vec(r, len)?;
    CpuTensor::new(shape, values)
}

fn write_host_factor(w: &mut impl Write, f: &HostFactor) -> std::io::Result<()> {
    let [rows, cols] = f.shape();
    w.write_all(&(rows as u64).to_le_bytes())?;
    w.write_all(&(cols as u64).to_le_bytes())?;
    write_f32_slice(w, f.values())
}

fn read_host_factor(r: &mut impl Read) -> Result<HostFactor, OffloadError> {
    let rows = read_u64(r)? as usize;
    let cols = read_u64(r)? as usize;
    let len = rows
        .checked_mul(cols)
        .ok_or(ResidencyError::SizeOverflow)?;
    let values = read_f32_vec(r, len)?;
    Ok(HostFactor::new(rows, cols, values)?)
}

// Keep unused imports silenced only if burn types differ across features.
#[allow(dead_code)]
fn _assert_imports_used() {
    let _ = IndexingUpdateOp::Add;
}
