use core::fmt;

use burn::module::{ModuleVisitor, Param};
use burn::nn::{
    Embedding, EmbeddingConfig, Gelu, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig,
    loss::CrossEntropyLoss,
};
use burn::prelude::*;
use burn::tensor::{DType, IndexingUpdateOp, Int, TensorData, activation::softmax};
use std::collections::HashSet;

use crate::layers::{
    lowrank_module::{LowRankLinearError, LowRankLinearModule},
    tiled_attention::{
        TILED_ATTENTION_BLOCK_SIZE, tiled_causal_attention, tiled_causal_attention_blocks,
    },
};
use crate::models::inference::KvCache;
use crate::sft::lora::{LayerLora, LoraAdapter, LoraLinear, TargetModule};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowRankTransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub seq_len: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub pad_token_id: usize,
    pub tie_weights: bool,
    pub moe_enabled: bool,
    pub moe_experts: usize,
    pub moe_start_layer: usize,
}

impl LowRankTransformerConfig {
    pub fn debug() -> Self {
        Self {
            vocab_size: 1024,
            d_model: 64,
            n_heads: 4,
            seq_len: 32,
            d_ff: 256,
            n_layers: 1,
            pad_token_id: 0,
            tie_weights: false,
            moe_enabled: false,
            moe_experts: 4,
            moe_start_layer: 0,
        }
    }

    pub fn small() -> Self {
        Self {
            vocab_size: 1024,
            d_model: 128,
            n_heads: 4,
            seq_len: 128,
            d_ff: 512,
            n_layers: 2,
            pad_token_id: 0,
            tie_weights: false,
            moe_enabled: false,
            moe_experts: 4,
            moe_start_layer: 0,
        }
    }

    pub fn validate(&self) -> Result<(), LowRankTransformerError> {
        if self.vocab_size < 2 || self.pad_token_id >= self.vocab_size {
            return Err(LowRankTransformerError::InvalidConfig(
                "vocabulary and padding token are invalid",
            ));
        }
        if self.d_model == 0 || self.d_model % 8 != 0 || self.d_ff == 0 || self.d_ff % 8 != 0 {
            return Err(LowRankTransformerError::InvalidConfig(
                "d_model and d_ff must be positive multiples of 8",
            ));
        }
        if self.n_heads == 0 || self.d_model % self.n_heads != 0 {
            return Err(LowRankTransformerError::InvalidConfig(
                "d_model must be divisible by a positive head count",
            ));
        }
        if self.seq_len < 2 || self.n_layers == 0 {
            return Err(LowRankTransformerError::InvalidConfig(
                "seq_len must be at least 2 and n_layers must be positive",
            ));
        }
        if self.d_model.checked_mul(4) != Some(self.d_ff) {
            return Err(LowRankTransformerError::InvalidConfig(
                "this prototype requires d_ff = 4 * d_model",
            ));
        }
        if self.moe_enabled
            && (self.moe_experts < 2
                || self.moe_experts > 16
                || self.moe_start_layer >= self.n_layers)
        {
            return Err(LowRankTransformerError::InvalidConfig(
                "MoE requires 2..=16 experts and a valid first MoE layer",
            ));
        }
        if self.d_model.checked_mul(3).is_none() {
            return Err(LowRankTransformerError::InvalidConfig(
                "fused QKV output dimension overflows",
            ));
        }
        Ok(())
    }

    /// Default low-rank factorization rank for this model: min(d_model, 64).
    pub fn default_lowrank_rank(&self) -> usize {
        self.d_model.clamp(1, 64)
    }
}

/// Matrix projection used everywhere in the Transformer. LowRank is the only
/// matrix-kernel implementation; the dense weight matrix is never materialized.
#[derive(Module, Debug)]
pub struct MatrixLinearModule {
    pub lowrank: LowRankLinearModule,
    #[module(skip)]
    pub in_features: usize,
    #[module(skip)]
    pub out_features: usize,
}

impl MatrixLinearModule {
    pub fn new(
        in_features: usize,
        out_features: usize,
        lowrank_rank: usize,
        device: &Device,
    ) -> Result<Self, LowRankTransformerError> {
        Ok(Self {
            lowrank: LowRankLinearModule::new(in_features, out_features, lowrank_rank, device)?,
            in_features,
            out_features,
        })
    }

    pub fn rank(&self) -> usize {
        self.lowrank.rank
    }

    pub fn forward(&self, input: Tensor<2>) -> Result<Tensor<2>, LowRankTransformerError> {
        Ok(self.lowrank.forward(input)?)
    }

    pub fn forward_three_parts(
        &self,
        input: Tensor<2>,
    ) -> Result<[Tensor<2>; 3], LowRankTransformerError> {
        Ok(self.lowrank.forward_three_parts(input)?)
    }

    pub fn forward_three_parts_blocks(
        &self,
        input: Tensor<2>,
        batch: usize,
        seq_len: usize,
        block_size: usize,
    ) -> Result<[Vec<Tensor<2>>; 3], LowRankTransformerError> {
        Ok(self
            .lowrank
            .forward_three_parts_blocks(input, batch, seq_len, block_size)?)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum LowRankTransformerError {
    InvalidConfig(&'static str),
    InvalidInput(&'static str),
    Backend(String),
    LowRank(LowRankLinearError),
}

impl fmt::Display for LowRankTransformerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid Transformer config: {message}"),
            Self::InvalidInput(message) => write!(f, "invalid Transformer input: {message}"),
            Self::Backend(message) => write!(f, "Transformer backend error: {message}"),
            Self::LowRank(error) => write!(f, "{error}"),
        }
    }
}

impl From<LowRankLinearError> for LowRankTransformerError {
    fn from(error: LowRankLinearError) -> Self {
        Self::LowRank(error)
    }
}

impl std::error::Error for LowRankTransformerError {}

/// Low-rank factorized Transformer with tiled causal attention and optional MoE.
#[derive(Module, Debug)]
pub struct LowRankTransformer {
    pub token_embedding: Embedding,
    pub position_embedding: Embedding,
    pub blocks: Vec<LowRankTransformerBlock>,
    pub final_norm: RmsNorm,
    pub lm_head: Option<Linear>,
    #[module(skip)]
    config: LowRankTransformerConfig,
}

impl LowRankTransformer {
    pub fn new(
        config: LowRankTransformerConfig,
        device: &Device,
    ) -> Result<Self, LowRankTransformerError> {
        let rank = config.default_lowrank_rank();
        Self::new_with_lowrank_rank(config, device, rank)
    }

    pub fn new_with_lowrank_rank(
        config: LowRankTransformerConfig,
        device: &Device,
        lowrank_rank: usize,
    ) -> Result<Self, LowRankTransformerError> {
        config.validate()?;

        let embedding_initializer = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        };
        let token_embedding = EmbeddingConfig::new(config.vocab_size, config.d_model)
            .with_initializer(embedding_initializer.clone())
            .init(device);
        let position_embedding = EmbeddingConfig::new(config.seq_len, config.d_model)
            .with_initializer(embedding_initializer.clone())
            .init(device);
        let norm_config = RmsNormConfig::new(config.d_model).with_epsilon(1e-6);
        let blocks = (0..config.n_layers)
            .map(|layer| LowRankTransformerBlock::new(&config, layer, device, lowrank_rank))
            .collect::<Result<Vec<_>, _>>()?;
        let final_norm = norm_config.init(device);
        let lm_head = if config.tie_weights {
            None
        } else {
            Some(
                LinearConfig::new(config.d_model, config.vocab_size)
                    .with_bias(false)
                    .with_initializer(embedding_initializer)
                    .init(device),
            )
        };

        Ok(Self {
            token_embedding,
            position_embedding,
            blocks,
            final_norm,
            lm_head,
            config,
        })
    }

    pub fn config(&self) -> &LowRankTransformerConfig {
        &self.config
    }

    pub fn lowrank_rank(&self) -> usize {
        self.blocks
            .first()
            .map(|block| block.qkv_projection.rank())
            .unwrap_or_else(|| self.config.default_lowrank_rank())
    }

    pub fn forward(&self, token_ids: Tensor<2, Int>) -> Result<Tensor<3>, LowRankTransformerError> {
        let [batch, seq_len] = token_ids.dims();
        if batch == 0 || seq_len == 0 || seq_len > self.config.seq_len {
            return Err(LowRankTransformerError::InvalidInput(
                "batch must be nonempty and sequence length must be within the configured maximum",
            ));
        }

        let (logits, _) = self.forward_with_aux_loss(token_ids)?;
        Ok(logits)
    }

    /// Returns logits and the sparse-router load-balancing loss.
    /// The auxiliary term is added only by the training objective, not inference.
    pub fn forward_with_aux_loss(
        &self,
        token_ids: Tensor<2, Int>,
    ) -> Result<(Tensor<3>, Tensor<1>), LowRankTransformerError> {
        let (logits, auxiliary_loss, _) = self.forward_with_aux_loss_and_routing(token_ids)?;
        Ok((logits, auxiliary_loss))
    }

    /// Training variant that also reports which experts received tokens in each MoE layer.
    pub fn forward_with_aux_loss_and_routing(
        &self,
        token_ids: Tensor<2, Int>,
    ) -> Result<(Tensor<3>, Tensor<1>, Vec<Vec<bool>>), LowRankTransformerError> {
        self.forward_with_adapter_aux_loss_and_routing(token_ids, None)
    }

    pub fn forward_with_adapter(
        &self,
        token_ids: Tensor<2, Int>,
        adapter: Option<&LoraAdapter>,
    ) -> Result<Tensor<3>, LowRankTransformerError> {
        let (logits, _) = self.forward_with_adapter_and_aux_loss(token_ids, adapter)?;
        Ok(logits)
    }

    pub fn forward_with_adapter_and_aux_loss(
        &self,
        token_ids: Tensor<2, Int>,
        adapter: Option<&LoraAdapter>,
    ) -> Result<(Tensor<3>, Tensor<1>), LowRankTransformerError> {
        let (logits, auxiliary_loss, _) =
            self.forward_with_adapter_aux_loss_and_routing(token_ids, adapter)?;
        Ok((logits, auxiliary_loss))
    }

    /// Adapter-aware forward. `None` is identical to the base-only path; when
    /// an adapter is supplied, each layer adds its LoRA residual only to the
    /// selected targets. Base parameters are not modified.
    pub fn forward_with_adapter_aux_loss_and_routing(
        &self,
        token_ids: Tensor<2, Int>,
        adapter: Option<&LoraAdapter>,
    ) -> Result<(Tensor<3>, Tensor<1>, Vec<Vec<bool>>), LowRankTransformerError> {
        self.forward_uncached_blocks(token_ids, adapter)
    }

    /// Uncached block forward for training: projections (base and optional
    /// LoRA) emit Q/K/V blocks directly and attention consumes those blocks
    /// without sequence slices or a KV cache.
    fn forward_uncached_blocks(
        &self,
        token_ids: Tensor<2, Int>,
        adapter: Option<&LoraAdapter>,
    ) -> Result<(Tensor<3>, Tensor<1>, Vec<Vec<bool>>), LowRankTransformerError> {
        let [batch, seq_len] = token_ids.dims();
        if batch == 0 || seq_len == 0 || seq_len > self.config.seq_len {
            return Err(LowRankTransformerError::InvalidInput(
                "batch must be nonempty and sequence length must be within the configured maximum",
            ));
        }
        let device = token_ids.device();
        let position_ids = Tensor::<1, Int>::arange(0..seq_len as i64, &device)
            .reshape([1, seq_len])
            .repeat_dim(0, batch);
        let mut hidden =
            self.token_embedding.forward(token_ids) + self.position_embedding.forward(position_ids);
        let mut auxiliary_loss = Tensor::<1>::zeros([1], &device);
        let mut active_experts_by_layer = Vec::with_capacity(self.blocks.len());
        for (layer_index, block) in self.blocks.iter().enumerate() {
            let layer_adapter = adapter.and_then(|adapter| adapter.layer(layer_index));
            let (next_hidden, block_auxiliary_loss, active_experts) =
                block.forward_uncached_blocks(hidden, layer_adapter)?;
            hidden = next_hidden;
            auxiliary_loss = auxiliary_loss + block_auxiliary_loss;
            active_experts_by_layer.push(active_experts);
        }
        let norm_out = self.final_norm.forward(hidden);
        let logits = self.output_logits(&norm_out);
        Ok((logits, auxiliary_loss, active_experts_by_layer))
    }

    /// Cached incremental forward with KV cache. `cache.layers` must have one
    /// slot per block; past keys/values are read and updated in place.
    pub fn forward_cached_with_adapter(
        &self,
        token_ids: Tensor<2, Int>,
        adapter: Option<&LoraAdapter>,
        cache: &mut KvCache,
    ) -> Result<(Tensor<3>, Tensor<1>, Vec<Vec<bool>>), LowRankTransformerError> {
        let (logits, _, auxiliary_loss, routing) =
            self.forward_with_hidden_cached(token_ids, adapter, cache)?;
        Ok((logits, auxiliary_loss, routing))
    }

    /// Cached forward returning `(logits, normalized_hidden, aux_loss, routing)`.
    /// The normalized hidden state `[batch, seq, d_model]` is used by MTP heads.
    pub fn forward_with_hidden_cached(
        &self,
        token_ids: Tensor<2, Int>,
        adapter: Option<&LoraAdapter>,
        cache: &mut KvCache,
    ) -> Result<(Tensor<3>, Tensor<3>, Tensor<1>, Vec<Vec<bool>>), LowRankTransformerError> {
        let [batch, seq_len] = token_ids.dims();
        if batch == 0 || seq_len == 0 {
            return Err(LowRankTransformerError::InvalidInput(
                "batch and sequence length must be nonempty",
            ));
        }
        if cache.layers.len() != self.blocks.len() {
            return Err(LowRankTransformerError::InvalidInput(
                "KV cache layer count does not match the Transformer",
            ));
        }
        let past_len = cache
            .past_len()
            .map_err(LowRankTransformerError::InvalidInput)?;
        if past_len + seq_len > self.config.seq_len {
            return Err(LowRankTransformerError::InvalidInput(
                "cached sequence length exceeds the configured maximum",
            ));
        }

        let device = token_ids.device();
        let position_ids =
            Tensor::<1, Int>::arange(past_len as i64..(past_len + seq_len) as i64, &device)
                .reshape([1, seq_len])
                .repeat_dim(0, batch);
        let mut hidden =
            self.token_embedding.forward(token_ids) + self.position_embedding.forward(position_ids);
        let mut auxiliary_loss = Tensor::<1>::zeros([1], &device);
        let mut active_experts_by_layer = Vec::with_capacity(self.blocks.len());
        for (layer_index, block) in self.blocks.iter().enumerate() {
            let layer_adapter = adapter.and_then(|adapter| adapter.layer(layer_index));
            let past = cache.layers[layer_index].take();
            let (next_hidden, new_keys, new_values, block_auxiliary_loss, active_experts) =
                block.forward_cached(hidden, past, layer_adapter)?;
            cache.layers[layer_index].keys = Some(new_keys);
            cache.layers[layer_index].values = Some(new_values);
            hidden = next_hidden;
            auxiliary_loss = auxiliary_loss + block_auxiliary_loss;
            active_experts_by_layer.push(active_experts);
        }

        let norm_out = self.final_norm.forward(hidden);
        let logits = self.output_logits(&norm_out);
        Ok((logits, norm_out, auxiliary_loss, active_experts_by_layer))
    }

    /// Vocabulary projection with BF16 operands and FP32 accumulation, matching
    /// the LowRank projections. The output and parameter gradients stay in the
    /// normalized hidden dtype (FP32) so loss computation remains stable.
    fn output_logits(&self, norm_out: &Tensor<3>) -> Tensor<3> {
        let [batch, seq_len, d_model] = norm_out.dims();
        let output_dtype = norm_out.dtype();
        let hidden_bf16 = norm_out
            .clone()
            .reshape([batch * seq_len, d_model])
            .cast(DType::BF16);
        // Burn's `Linear` stores its weight as `[d_model, vocab]`; a tied
        // vocabulary projection reuses `token_embedding.weight` (`[vocab,
        // d_model]`), so only that branch needs a transpose.
        let logits = match &self.lm_head {
            Some(lm_head) => hidden_bf16.matmul(lm_head.weight.val().cast(DType::BF16)),
            None => hidden_bf16.matmul(
                self.token_embedding
                    .weight
                    .val()
                    .cast(DType::BF16)
                    .transpose(),
            ),
        }
        .cast(DType::F32);
        let logits = if logits.dtype() == output_dtype {
            logits
        } else {
            logits.cast(output_dtype)
        };
        logits.reshape([batch, seq_len, self.config.vocab_size])
    }

    /// Parameter IDs belonging only to experts that were not selected in this forward pass.
    /// Missing gradients are permitted for these IDs and for no other model parameter.
    pub fn inactive_moe_parameter_ids(
        &self,
        active_experts_by_layer: &[Vec<bool>],
    ) -> Result<HashSet<u64>, LowRankTransformerError> {
        if active_experts_by_layer.len() != self.blocks.len() {
            return Err(LowRankTransformerError::InvalidInput(
                "MoE activity metadata does not match the Transformer layer count",
            ));
        }
        let mut inactive_ids = HashSet::new();
        for (block, active) in self.blocks.iter().zip(active_experts_by_layer) {
            if block.moe_router.is_none() {
                if !active.is_empty() {
                    return Err(LowRankTransformerError::InvalidInput(
                        "dense layer unexpectedly reported MoE expert activity",
                    ));
                }
                continue;
            }
            let expert_count = block.moe_extra_experts.len() + 1;
            if active.len() != expert_count {
                return Err(LowRankTransformerError::InvalidInput(
                    "MoE activity metadata has an invalid expert count",
                ));
            }
            for (expert_index, is_active) in active.iter().copied().enumerate() {
                if is_active {
                    continue;
                }
                let mut collector = ParameterIdCollector::default();
                if expert_index == 0 {
                    block.ffn_expand.visit(&mut collector);
                    block.ffn_contract.visit(&mut collector);
                } else {
                    block.moe_extra_experts[expert_index - 1].visit(&mut collector);
                }
                inactive_ids.extend(collector.ids);
            }
        }
        Ok(inactive_ids)
    }

    pub fn next_token_loss(
        &self,
        logits: Tensor<3>,
        token_ids: Tensor<2, Int>,
    ) -> Result<Tensor<1>, LowRankTransformerError> {
        let [batch, seq_len, vocab_size] = logits.dims();
        if batch == 0
            || seq_len < 2
            || seq_len > self.config.seq_len
            || token_ids.dims() != [batch, seq_len]
            || vocab_size != self.config.vocab_size
        {
            return Err(LowRankTransformerError::InvalidInput(
                "logits and token IDs must have matching [batch, sequence] dimensions",
            ));
        }

        let predictions = logits
            .slice([0..batch, 0..seq_len - 1, 0..vocab_size])
            .reshape([batch * (seq_len - 1), vocab_size]);
        let device = token_ids.device();
        let targets = token_ids
            .slice([0..batch, 1..seq_len])
            .reshape([batch * (seq_len - 1)]);
        let loss = CrossEntropyLoss::new(Some(self.config.pad_token_id), &device);

        Ok(loss.forward(predictions, targets))
    }
}

fn apply_matrix_with_adapter(
    base: &MatrixLinearModule,
    adapter: Option<&LoraLinear>,
    input: Tensor<2>,
) -> Result<Tensor<2>, LowRankTransformerError> {
    let output = base.forward(input.clone())?;
    Ok(match adapter {
        Some(lora) => output + lora.forward(input),
        None => output,
    })
}

/// Adds a LoRA projection's aligned sequence blocks to the base Q/K/V blocks.
/// Base blocks arrive in BF16 from `forward_three_parts_blocks`; the cached
/// adapter path adds the FP32 LoRA residual before casting to BF16 for
/// attention, so cast the base block through FP32 here as well to keep both
/// paths numerically aligned.
fn add_lora_projection_blocks(
    base_blocks: Vec<Tensor<2>>,
    adapter: Option<&LoraLinear>,
    input: Tensor<2>,
    batch: usize,
    seq_len: usize,
) -> Vec<Tensor<2>> {
    let Some(lora) = adapter else {
        return base_blocks;
    };
    let deltas = lora.forward_blocks(input, batch, seq_len, TILED_ATTENTION_BLOCK_SIZE);
    debug_assert_eq!(base_blocks.len(), deltas.len());
    base_blocks
        .into_iter()
        .zip(deltas)
        .map(|(base, delta)| (base.cast(DType::F32) + delta).cast(DType::BF16))
        .collect()
}

#[derive(Module, Debug)]
pub struct LowRankTransformerBlock {
    pub attention_norm: RmsNorm,
    pub qkv_projection: MatrixLinearModule,
    pub attention_output: MatrixLinearModule,
    pub ffn_norm: RmsNorm,
    pub ffn_expand: MatrixLinearModule,
    pub ffn_contract: MatrixLinearModule,
    pub activation: Gelu,
    #[module(skip)]
    d_model: usize,
    #[module(skip)]
    n_heads: usize,
    #[module(skip)]
    head_dim: usize,
    pub moe_router: Option<Linear>,
    pub moe_extra_experts: Vec<LowRankExpert>,
}

impl LowRankTransformerBlock {
    fn new(
        config: &LowRankTransformerConfig,
        layer_index: usize,
        device: &Device,
        lowrank_rank: usize,
    ) -> Result<Self, LowRankTransformerError> {
        let head_dim = config.d_model / config.n_heads;
        let use_moe = config.moe_enabled && layer_index >= config.moe_start_layer;
        let moe_router = if use_moe {
            Some(
                LinearConfig::new(config.d_model, config.moe_experts)
                    .with_bias(true)
                    .init(device),
            )
        } else {
            None
        };
        let moe_extra_experts = if use_moe {
            (1..config.moe_experts)
                .map(|_| LowRankExpert::new(config.d_model, config.d_ff, device, lowrank_rank))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        Ok(Self {
            attention_norm: RmsNormConfig::new(config.d_model)
                .with_epsilon(1e-6)
                .init(device),
            qkv_projection: MatrixLinearModule::new(
                config.d_model,
                config.d_model * 3,
                lowrank_rank,
                device,
            )?,
            attention_output: MatrixLinearModule::new(
                config.d_model,
                config.d_model,
                lowrank_rank,
                device,
            )?,
            ffn_norm: RmsNormConfig::new(config.d_model)
                .with_epsilon(1e-6)
                .init(device),
            ffn_expand: MatrixLinearModule::new(config.d_model, config.d_ff, lowrank_rank, device)?,
            ffn_contract: MatrixLinearModule::new(
                config.d_ff,
                config.d_model,
                lowrank_rank,
                device,
            )?,
            activation: Gelu::new(),
            d_model: config.d_model,
            n_heads: config.n_heads,
            head_dim,
            moe_router,
            moe_extra_experts,
        })
    }

    /// Uncached block forward for training: Q/K/V (base and optional LoRA) are
    /// projected as sequence blocks and passed straight to block attention,
    /// avoiding autodiff sequence slices on full-size Q/K/V tensors.
    pub(crate) fn forward_uncached_blocks(
        &self,
        hidden: Tensor<3>,
        layer_lora: Option<&LayerLora>,
    ) -> Result<(Tensor<3>, Tensor<1>, Vec<bool>), LowRankTransformerError> {
        let [batch, seq_len, d_model] = hidden.dims();
        let normalized = self.attention_norm.forward(hidden.clone());
        let normalized_flat = normalized.reshape([batch * seq_len, d_model]);
        let [query_blocks, key_blocks, value_blocks] =
            self.qkv_projection.forward_three_parts_blocks(
                normalized_flat.clone(),
                batch,
                seq_len,
                TILED_ATTENTION_BLOCK_SIZE,
            )?;
        let query_blocks = add_lora_projection_blocks(
            query_blocks,
            layer_lora.and_then(|layer| layer.get(TargetModule::Q)),
            normalized_flat.clone(),
            batch,
            seq_len,
        );
        let key_blocks = add_lora_projection_blocks(
            key_blocks,
            layer_lora.and_then(|layer| layer.get(TargetModule::K)),
            normalized_flat.clone(),
            batch,
            seq_len,
        );
        let value_blocks = add_lora_projection_blocks(
            value_blocks,
            layer_lora.and_then(|layer| layer.get(TargetModule::V)),
            normalized_flat,
            batch,
            seq_len,
        );
        let to_heads = |blocks: Vec<Tensor<2>>| -> Vec<Tensor<4>> {
            blocks
                .into_iter()
                .map(|block| {
                    let [rows, _] = block.dims();
                    let block_len = rows / batch;
                    block
                        .reshape([batch, block_len, self.n_heads, self.head_dim])
                        .swap_dims(1, 2)
                })
                .collect()
        };
        let attention = tiled_causal_attention_blocks(
            to_heads(query_blocks),
            to_heads(key_blocks),
            to_heads(value_blocks),
        );
        let attention = attention
            .swap_dims(1, 2)
            .reshape([batch * seq_len, d_model]);
        let attention = apply_matrix_with_adapter(
            &self.attention_output,
            layer_lora.and_then(|layer| layer.o.as_ref()),
            attention,
        )?
        .reshape([batch, seq_len, d_model]);
        let hidden = hidden + attention;

        let normalized = self.ffn_norm.forward(hidden.clone());
        let flat = normalized.reshape([batch * seq_len, d_model]);
        let (contracted, auxiliary_loss, active_experts) = if self.moe_router.is_some() {
            self.forward_sparse_moe(flat, layer_lora)?
        } else {
            let expanded = apply_matrix_with_adapter(
                &self.ffn_expand,
                layer_lora.and_then(|layer| layer.ffn_expand.as_ref()),
                flat,
            )?
            .reshape([batch * seq_len, 4 * d_model]);
            let activated = self.activation.forward(expanded);
            let contracted = apply_matrix_with_adapter(
                &self.ffn_contract,
                layer_lora.and_then(|layer| layer.ffn_contract.as_ref()),
                activated.reshape([batch * seq_len, 4 * d_model]),
            )?;
            (
                contracted,
                Tensor::<1>::zeros([1], &hidden.device()),
                Vec::new(),
            )
        };
        Ok((
            hidden + contracted.reshape([batch, seq_len, d_model]),
            auxiliary_loss,
            active_experts,
        ))
    }

    /// Cached block forward: consumes optional past `(keys, values)` and returns
    /// the updated full key/value tensors alongside the block output.
    pub(crate) fn forward_cached(
        &self,
        hidden: Tensor<3>,
        past: Option<(Tensor<4>, Tensor<4>)>,
        layer_lora: Option<&LayerLora>,
    ) -> Result<(Tensor<3>, Tensor<4>, Tensor<4>, Tensor<1>, Vec<bool>), LowRankTransformerError>
    {
        let [batch, seq_len, d_model] = hidden.dims();
        let past_len = past.as_ref().map(|(keys, _)| keys.dims()[2]).unwrap_or(0);
        if let Some((ref keys, ref values)) = past {
            if keys.dims()[0] != batch
                || keys.dims()[1] != self.n_heads
                || keys.dims()[3] != self.head_dim
                || values.dims() != keys.dims()
            {
                return Err(LowRankTransformerError::InvalidInput(
                    "KV cache shape does not match the Transformer block",
                ));
            }
        }

        let normalized = self.attention_norm.forward(hidden.clone());
        let normalized_flat = normalized.reshape([batch * seq_len, d_model]);
        // Project Q/K/V directly into separate outputs instead of materializing
        // a wide [batch*seq, 3*d_model] tensor and slicing it: each slice's
        // backward allocated a full-sized zeros buffer for the wide tensor.
        let [mut query_flat, mut key_flat, mut value_flat] = self
            .qkv_projection
            .forward_three_parts(normalized_flat.clone())?;
        if let Some(layer_lora) = layer_lora {
            if let Some(lora) = layer_lora.get(TargetModule::Q) {
                query_flat = query_flat + lora.forward(normalized_flat.clone());
            }
            if let Some(lora) = layer_lora.get(TargetModule::K) {
                key_flat = key_flat + lora.forward(normalized_flat.clone());
            }
            if let Some(lora) = layer_lora.get(TargetModule::V) {
                value_flat = value_flat + lora.forward(normalized_flat);
            }
        }

        // Match the uncached block path: projection outputs already carry
        // BF16 precision, so attention runs BF16 matmuls with FP32 softmax and
        // the KV cache keeps those BF16 values.
        let query = query_flat
            .cast(DType::BF16)
            .reshape([batch, seq_len, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let key = key_flat
            .cast(DType::BF16)
            .reshape([batch, seq_len, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let value = value_flat
            .cast(DType::BF16)
            .reshape([batch, seq_len, self.n_heads, self.head_dim])
            .swap_dims(1, 2);

        let (full_key, full_value) = match past {
            Some((past_key, past_value)) => (
                Tensor::cat(vec![past_key, key], 2),
                Tensor::cat(vec![past_value, value], 2),
            ),
            None => (key, value),
        };
        let attention = tiled_causal_attention(
            query,
            full_key.clone(),
            full_value.clone(),
            past_len,
            TILED_ATTENTION_BLOCK_SIZE,
        );
        let attention = attention
            .swap_dims(1, 2)
            .reshape([batch * seq_len, self.d_model]);
        let attention = apply_matrix_with_adapter(
            &self.attention_output,
            layer_lora.and_then(|layer| layer.o.as_ref()),
            attention,
        )?
        .reshape([batch, seq_len, self.d_model]);
        let hidden = hidden + attention;

        let normalized = self.ffn_norm.forward(hidden.clone());
        let flat = normalized.reshape([batch * seq_len, self.d_model]);
        let (contracted, auxiliary_loss, active_experts) = if self.moe_router.is_some() {
            self.forward_sparse_moe(flat, layer_lora)?
        } else {
            let expanded = apply_matrix_with_adapter(
                &self.ffn_expand,
                layer_lora.and_then(|layer| layer.ffn_expand.as_ref()),
                flat,
            )?
            .reshape([batch * seq_len, 4 * self.d_model]);
            let activated = self.activation.forward(expanded);
            let contracted = apply_matrix_with_adapter(
                &self.ffn_contract,
                layer_lora.and_then(|layer| layer.ffn_contract.as_ref()),
                activated.reshape([batch * seq_len, 4 * self.d_model]),
            )?;
            (
                contracted,
                Tensor::<1>::zeros([1], &hidden.device()),
                Vec::new(),
            )
        };
        Ok((
            hidden + contracted.reshape([batch, seq_len, self.d_model]),
            full_key,
            full_value,
            auxiliary_loss,
            active_experts,
        ))
    }

    fn forward_sparse_moe(
        &self,
        flat: Tensor<2>,
        layer_lora: Option<&LayerLora>,
    ) -> Result<(Tensor<2>, Tensor<1>, Vec<bool>), LowRankTransformerError> {
        let [tokens, width] = flat.dims();
        let router = self
            .moe_router
            .as_ref()
            .expect("sparse MoE requires a router");
        let probabilities = softmax(router.forward(flat.clone()), 1);
        let routes = probabilities.clone().argmax(1).reshape([tokens]);
        let device = flat.device();
        let route_values = routes
            .try_into_data()
            .map_err(|error| {
                LowRankTransformerError::Backend(format!(
                    "could not read MoE routing decisions: {error}"
                ))
            })?
            .try_to_vec::<i32>()
            .map_err(|error| {
                LowRankTransformerError::Backend(format!(
                    "could not decode MoE routing decisions: {error}"
                ))
            })?;

        let experts = self.moe_extra_experts.len() + 1;
        let mut expert_token_indices = vec![Vec::<i32>::new(); experts];
        for (token_index, route) in route_values.into_iter().enumerate() {
            if route < 0 || route as usize >= experts {
                return Err(LowRankTransformerError::InvalidInput(
                    "router selected an invalid expert",
                ));
            }
            expert_token_indices[route as usize].push(token_index as i32);
        }
        let active_experts = expert_token_indices
            .iter()
            .map(|indices| !indices.is_empty())
            .collect();
        let mut output = Tensor::<2>::zeros([tokens, width], &device);
        let mut balance_loss = Tensor::<1>::zeros([1], &device);
        for (expert_index, token_ids) in expert_token_indices.into_iter().enumerate() {
            let count = token_ids.len();
            let mean_probability = probabilities
                .clone()
                .slice([0..tokens, expert_index..expert_index + 1])
                .mean();
            let fraction = count as f32 / tokens as f32;
            balance_loss = balance_loss + mean_probability.mul_scalar(fraction * experts as f32);
            if count == 0 {
                continue;
            }
            let indices = Tensor::<1, Int>::from_data(TensorData::new(token_ids, [count]), &device);
            let expert_input = flat.clone().select(0, indices.clone());
            let expert_output = if expert_index == 0 {
                let expanded = apply_matrix_with_adapter(
                    &self.ffn_expand,
                    layer_lora.and_then(|layer| layer.ffn_expand.as_ref()),
                    expert_input,
                )?
                .reshape([count, 4 * width]);
                let activated = self.activation.forward(expanded);
                apply_matrix_with_adapter(
                    &self.ffn_contract,
                    layer_lora.and_then(|layer| layer.ffn_contract.as_ref()),
                    activated.reshape([count, 4 * width]),
                )?
            } else {
                // Block FFN LoRA is shared across all routed experts of a layer.
                let expert = &self.moe_extra_experts[expert_index - 1];
                let expanded = apply_matrix_with_adapter(
                    &expert.expand,
                    layer_lora.and_then(|layer| layer.ffn_expand.as_ref()),
                    expert_input,
                )?;
                let activated = self.activation.forward(expanded);
                apply_matrix_with_adapter(
                    &expert.contract,
                    layer_lora.and_then(|layer| layer.ffn_contract.as_ref()),
                    activated,
                )?
            };
            let gate = probabilities
                .clone()
                .select(0, indices.clone())
                .slice([0..count, expert_index..expert_index + 1]);
            let expert_output = expert_output * gate;
            output = output.select_assign(0, indices, expert_output, IndexingUpdateOp::Add);
        }
        Ok((output, balance_loss, active_experts))
    }
}

#[derive(Default)]
struct ParameterIdCollector {
    ids: Vec<u64>,
}

impl ModuleVisitor for ParameterIdCollector {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.ids.push(param.id.val());
    }
}

/// Additional experts use the same compact LowRank FFN parameterization as expert zero.
#[derive(Module, Debug)]
pub struct LowRankExpert {
    pub(crate) expand: MatrixLinearModule,
    pub(crate) contract: MatrixLinearModule,
    pub(crate) activation: Gelu,
}
impl LowRankExpert {
    fn new(
        d_model: usize,
        d_ff: usize,
        device: &Device,
        lowrank_rank: usize,
    ) -> Result<Self, LowRankTransformerError> {
        Ok(Self {
            expand: MatrixLinearModule::new(d_model, d_ff, lowrank_rank, device)?,
            contract: MatrixLinearModule::new(d_ff, d_model, lowrank_rank, device)?,
            activation: Gelu::new(),
        })
    }
}

/// Loads a current (record version 3) LowRank checkpoint. Legacy Octonion
/// records v1/v2 and non-LowRank formats are intentionally rejected.
pub fn load_transformer_checkpoint(
    path: impl AsRef<std::path::Path>,
    config: LowRankTransformerConfig,
    device: &Device,
    model_record_version: u32,
    lowrank_rank: usize,
) -> Result<LowRankTransformer, Box<dyn std::error::Error + Send + Sync>> {
    if model_record_version != 3 {
        return Err(format!(
            "unsupported model checkpoint record version {model_record_version}; only LowRank record version 3 is supported (legacy Octonion checkpoints cannot be loaded)"
        )
        .into());
    }
    Ok(
        LowRankTransformer::new_with_lowrank_rank(config, device, lowrank_rank)?
            .try_load_file(path)?
            .valid(),
    )
}

#[cfg(test)]
mod moe_config_tests {
    use super::LowRankTransformerConfig;

    #[test]
    fn accepts_sparse_moe_configuration() {
        let mut config = LowRankTransformerConfig::debug();
        config.moe_enabled = true;
        config.moe_experts = 4;
        config.moe_start_layer = 0;
        assert!(config.validate().is_ok());
    }

    #[test]
    fn rejects_invalid_expert_count() {
        let mut config = LowRankTransformerConfig::debug();
        config.moe_enabled = true;
        config.moe_experts = 1;
        assert!(config.validate().is_err());
        config.moe_experts = 17;
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_moe_start_layer_outside_model() {
        let mut config = LowRankTransformerConfig::debug();
        config.moe_enabled = true;
        config.moe_start_layer = config.n_layers;
        assert!(config.validate().is_err());
    }
}
