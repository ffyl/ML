use core::fmt;

use burn::module::{ModuleVisitor, Param};
use burn::nn::{
    Embedding, EmbeddingConfig, Gelu, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig,
    attention::generate_autoregressive_mask, loss::CrossEntropyLoss,
};
use burn::prelude::*;
use burn::tensor::{IndexingUpdateOp, Int, TensorData, activation::softmax};
use std::collections::HashSet;

use crate::layers::{
    lowrank_module::{LowRankLinearError, LowRankLinearModule},
    octonion_module::{OctonionLinearModule, OctonionLinearModuleError},
};
use crate::sft::lora::{LayerLora, LoraAdapter, LoraLinear, TargetModule};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OctonionTransformerConfig {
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

impl OctonionTransformerConfig {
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

    pub fn validate(&self) -> Result<(), OctonionTransformerError> {
        if self.vocab_size < 2 || self.pad_token_id >= self.vocab_size {
            return Err(OctonionTransformerError::InvalidConfig(
                "vocabulary and padding token are invalid",
            ));
        }
        if self.d_model == 0 || self.d_model % 8 != 0 || self.d_ff == 0 || self.d_ff % 8 != 0 {
            return Err(OctonionTransformerError::InvalidConfig(
                "d_model and d_ff must be positive multiples of 8",
            ));
        }
        if self.n_heads == 0 || self.d_model % self.n_heads != 0 {
            return Err(OctonionTransformerError::InvalidConfig(
                "d_model must be divisible by a positive head count",
            ));
        }
        if self.seq_len < 2 || self.n_layers == 0 {
            return Err(OctonionTransformerError::InvalidConfig(
                "seq_len must be at least 2 and n_layers must be positive",
            ));
        }
        if self.d_model.checked_mul(4) != Some(self.d_ff) {
            return Err(OctonionTransformerError::InvalidConfig(
                "this prototype requires d_ff = 4 * d_model",
            ));
        }
        if self.moe_enabled
            && (self.moe_experts < 2
                || self.moe_experts > 16
                || self.moe_start_layer >= self.n_layers)
        {
            return Err(OctonionTransformerError::InvalidConfig(
                "MoE requires 2..=16 experts and a valid first MoE layer",
            ));
        }
        if self.d_model.checked_mul(3).is_none() {
            return Err(OctonionTransformerError::InvalidConfig(
                "fused QKV output dimension overflows",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MatrixKernel {
    #[default]
    Octonion,
    LowRank,
}

impl MatrixKernel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Octonion => "octonion",
            Self::LowRank => "lowrank",
        }
    }
}

#[derive(Module, Debug)]
pub struct MatrixLinearModule {
    pub octonion: Option<OctonionLinearModule>,
    pub lowrank: Option<LowRankLinearModule>,
    #[module(skip)]
    pub matrix_kernel: MatrixKernel,
    #[module(skip)]
    pub in_features: usize,
    #[module(skip)]
    pub out_features: usize,
}

impl MatrixLinearModule {
    pub fn new(
        in_features: usize,
        out_features: usize,
        matrix_kernel: MatrixKernel,
        lowrank_rank: usize,
        device: &Device,
    ) -> Result<Self, OctonionTransformerError> {
        let (octonion, lowrank) = match matrix_kernel {
            MatrixKernel::Octonion => (
                Some(OctonionLinearModule::new(
                    in_features,
                    out_features,
                    device,
                )?),
                None,
            ),
            MatrixKernel::LowRank => (
                None,
                Some(LowRankLinearModule::new(
                    in_features,
                    out_features,
                    lowrank_rank,
                    device,
                )?),
            ),
        };
        Ok(Self {
            octonion,
            lowrank,
            matrix_kernel,
            in_features,
            out_features,
        })
    }

    pub fn from_octonion(
        module: OctonionLinearModule,
        in_features: usize,
        out_features: usize,
    ) -> Self {
        Self {
            octonion: Some(module),
            lowrank: None,
            matrix_kernel: MatrixKernel::Octonion,
            in_features,
            out_features,
        }
    }

    pub fn forward(&self, input: Tensor<2>) -> Result<Tensor<2>, OctonionTransformerError> {
        match (&self.octonion, &self.lowrank) {
            (Some(module), None) => Ok(module.forward(input)?),
            (None, Some(module)) => Ok(module.forward(input)?),
            _ => Err(OctonionTransformerError::InvalidInput(
                "matrix projection has an invalid implementation state",
            )),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum OctonionTransformerError {
    InvalidConfig(&'static str),
    InvalidInput(&'static str),
    Octonion(OctonionLinearModuleError),
    LowRank(LowRankLinearError),
}

impl fmt::Display for OctonionTransformerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid Transformer config: {message}"),
            Self::InvalidInput(message) => write!(f, "invalid Transformer input: {message}"),
            Self::Octonion(error) => write!(f, "{error}"),
            Self::LowRank(error) => write!(f, "{error}"),
        }
    }
}

impl From<LowRankLinearError> for OctonionTransformerError {
    fn from(error: LowRankLinearError) -> Self {
        Self::LowRank(error)
    }
}

impl std::error::Error for OctonionTransformerError {}

impl From<OctonionLinearModuleError> for OctonionTransformerError {
    fn from(error: OctonionLinearModuleError) -> Self {
        Self::Octonion(error)
    }
}

#[derive(Module, Debug)]
pub struct OctonionTransformer {
    pub token_embedding: Embedding,
    pub position_embedding: Embedding,
    pub blocks: Vec<OctonionTransformerBlock>,
    pub final_norm: RmsNorm,
    pub lm_head: Option<Linear>,
    #[module(skip)]
    config: OctonionTransformerConfig,
}

impl OctonionTransformer {
    pub fn new(
        config: OctonionTransformerConfig,
        device: &Device,
    ) -> Result<Self, OctonionTransformerError> {
        Self::new_with_matrix_kernel(config, device, MatrixKernel::Octonion, 64)
    }

    pub fn new_with_matrix_kernel(
        config: OctonionTransformerConfig,
        device: &Device,
        matrix_kernel: MatrixKernel,
        lowrank_rank: usize,
    ) -> Result<Self, OctonionTransformerError> {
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
            .map(|layer| {
                OctonionTransformerBlock::new(&config, layer, device, matrix_kernel, lowrank_rank)
            })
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

    pub fn forward(
        &self,
        token_ids: Tensor<2, Int>,
    ) -> Result<Tensor<3>, OctonionTransformerError> {
        let [batch, seq_len] = token_ids.dims();
        if batch == 0 || seq_len == 0 || seq_len > self.config.seq_len {
            return Err(OctonionTransformerError::InvalidInput(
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
    ) -> Result<(Tensor<3>, Tensor<1>), OctonionTransformerError> {
        let (logits, auxiliary_loss, _) = self.forward_with_aux_loss_and_routing(token_ids)?;
        Ok((logits, auxiliary_loss))
    }

    /// Training variant that also reports which experts received tokens in each MoE layer.
    pub fn forward_with_aux_loss_and_routing(
        &self,
        token_ids: Tensor<2, Int>,
    ) -> Result<(Tensor<3>, Tensor<1>, Vec<Vec<bool>>), OctonionTransformerError> {
        self.forward_with_adapter_aux_loss_and_routing(token_ids, None)
    }

    pub fn forward_with_adapter(
        &self,
        token_ids: Tensor<2, Int>,
        adapter: Option<&LoraAdapter>,
    ) -> Result<Tensor<3>, OctonionTransformerError> {
        let (logits, _) = self.forward_with_adapter_and_aux_loss(token_ids, adapter)?;
        Ok(logits)
    }

    pub fn forward_with_adapter_and_aux_loss(
        &self,
        token_ids: Tensor<2, Int>,
        adapter: Option<&LoraAdapter>,
    ) -> Result<(Tensor<3>, Tensor<1>), OctonionTransformerError> {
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
    ) -> Result<(Tensor<3>, Tensor<1>, Vec<Vec<bool>>), OctonionTransformerError> {
        let [batch, seq_len] = token_ids.dims();
        if batch == 0 || seq_len == 0 || seq_len > self.config.seq_len {
            return Err(OctonionTransformerError::InvalidInput(
                "batch must be nonempty and sequence length must be within the configured maximum",
            ));
        }
        let device = token_ids.device();
        let position_ids =
            Tensor::<1, Int>::arange(0..seq_len as i64, &device).reshape([1, seq_len]);
        let position_ids = position_ids.repeat_dim(0, batch);
        let mut hidden =
            self.token_embedding.forward(token_ids) + self.position_embedding.forward(position_ids);
        let causal_mask = generate_autoregressive_mask(batch, seq_len, &device);
        let mut auxiliary_loss = Tensor::<1>::zeros([1], &device);
        let mut active_experts_by_layer = Vec::with_capacity(self.blocks.len());
        for (layer_index, block) in self.blocks.iter().enumerate() {
            let layer_adapter = adapter.and_then(|adapter| adapter.layer(layer_index));
            let (next_hidden, block_auxiliary_loss, active_experts) =
                block.forward_with_layer_adapter(hidden, causal_mask.clone(), layer_adapter)?;
            hidden = next_hidden;
            auxiliary_loss = auxiliary_loss + block_auxiliary_loss;
            active_experts_by_layer.push(active_experts);
        }

        let norm_out = self.final_norm.forward(hidden);
        let logits = if let Some(ref lm_head) = self.lm_head {
            lm_head.forward(norm_out)
        } else {
            // Model tensors and parameters are FP32. Keep this matmul in FP32:
            // the tied projection must not use the Octonion dense_fp16 path.
            let [batch, seq_len, d_model] = norm_out.dims();
            norm_out
                .reshape([batch * seq_len, d_model])
                .matmul(self.token_embedding.weight.val().transpose())
                .reshape([batch, seq_len, self.config.vocab_size])
        };
        Ok((logits, auxiliary_loss, active_experts_by_layer))
    }

    /// Parameter IDs belonging only to experts that were not selected in this forward pass.
    /// Missing gradients are permitted for these IDs and for no other model parameter.
    pub fn inactive_moe_parameter_ids(
        &self,
        active_experts_by_layer: &[Vec<bool>],
    ) -> Result<HashSet<u64>, OctonionTransformerError> {
        if active_experts_by_layer.len() != self.blocks.len() {
            return Err(OctonionTransformerError::InvalidInput(
                "MoE activity metadata does not match the Transformer layer count",
            ));
        }
        let mut inactive_ids = HashSet::new();
        for (block, active) in self.blocks.iter().zip(active_experts_by_layer) {
            if block.moe_router.is_none() {
                if !active.is_empty() {
                    return Err(OctonionTransformerError::InvalidInput(
                        "dense layer unexpectedly reported MoE expert activity",
                    ));
                }
                continue;
            }
            let expert_count = block.moe_extra_experts.len() + 1;
            if active.len() != expert_count {
                return Err(OctonionTransformerError::InvalidInput(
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
    ) -> Result<Tensor<1>, OctonionTransformerError> {
        let [batch, seq_len, vocab_size] = logits.dims();
        if batch == 0
            || seq_len < 2
            || seq_len > self.config.seq_len
            || token_ids.dims() != [batch, seq_len]
            || vocab_size != self.config.vocab_size
        {
            return Err(OctonionTransformerError::InvalidInput(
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
) -> Result<Tensor<2>, OctonionTransformerError> {
    let output = base.forward(input.clone())?;
    Ok(match adapter {
        Some(lora) => output + lora.forward(input),
        None => output,
    })
}

#[derive(Module, Debug)]
pub struct OctonionTransformerBlock {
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
    // Appended after the original fields to preserve dense-checkpoint parameter ordering.
    pub moe_router: Option<Linear>,
    pub moe_extra_experts: Vec<OctonionExpert>,
}

impl OctonionTransformerBlock {
    fn new(
        config: &OctonionTransformerConfig,
        layer_index: usize,
        device: &Device,
        matrix_kernel: MatrixKernel,
        lowrank_rank: usize,
    ) -> Result<Self, OctonionTransformerError> {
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
                .map(|_| {
                    OctonionExpert::new(
                        config.d_model,
                        config.d_ff,
                        device,
                        matrix_kernel,
                        lowrank_rank,
                    )
                })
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
                matrix_kernel,
                lowrank_rank,
                device,
            )?,
            attention_output: MatrixLinearModule::new(
                config.d_model,
                config.d_model,
                matrix_kernel,
                lowrank_rank,
                device,
            )?,
            ffn_norm: RmsNormConfig::new(config.d_model)
                .with_epsilon(1e-6)
                .init(device),
            ffn_expand: MatrixLinearModule::new(
                config.d_model,
                config.d_ff,
                matrix_kernel,
                lowrank_rank,
                device,
            )?,
            ffn_contract: MatrixLinearModule::new(
                config.d_ff,
                config.d_model,
                matrix_kernel,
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

    fn forward_with_layer_adapter(
        &self,
        hidden: Tensor<3>,
        causal_mask: Tensor<3, burn::tensor::Bool>,
        layer_lora: Option<&LayerLora>,
    ) -> Result<(Tensor<3>, Tensor<1>, Vec<bool>), OctonionTransformerError> {
        let [batch, seq_len, d_model] = hidden.dims();
        let device = hidden.device();
        let normalized = self.attention_norm.forward(hidden.clone());
        let normalized_flat = normalized.reshape([batch * seq_len, d_model]);
        let mut qkv_flat = self.qkv_projection.forward(normalized_flat.clone())?;
        if let Some(layer_lora) = layer_lora {
            let mut any_qkv_adapter = false;
            let mut qkv_deltas = Vec::with_capacity(3);
            for target in [TargetModule::Q, TargetModule::K, TargetModule::V] {
                match layer_lora.get(target) {
                    Some(lora) => {
                        any_qkv_adapter = true;
                        qkv_deltas.push(lora.forward(normalized_flat.clone()));
                    }
                    None => qkv_deltas.push(Tensor::<2>::zeros([batch * seq_len, d_model], &device)),
                }
            }
            if any_qkv_adapter {
                qkv_flat = qkv_flat + Tensor::cat(qkv_deltas, 1);
            }
        }
        let qkv = qkv_flat.reshape([batch, seq_len, 3 * self.d_model]);

        let query = qkv
            .clone()
            .slice([0..batch, 0..seq_len, 0..self.d_model])
            .reshape([batch, seq_len, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let key = qkv
            .clone()
            .slice([0..batch, 0..seq_len, self.d_model..2 * self.d_model])
            .reshape([batch, seq_len, self.n_heads, self.head_dim])
            .swap_dims(1, 2);
        let value = qkv
            .slice([0..batch, 0..seq_len, 2 * self.d_model..3 * self.d_model])
            .reshape([batch, seq_len, self.n_heads, self.head_dim])
            .swap_dims(1, 2);

        let scores = query
            .matmul(key.transpose())
            .div_scalar((self.head_dim as f32).sqrt());
        let mask = causal_mask.reshape([batch, 1, seq_len, seq_len]);
        let attention = softmax(scores.mask_fill(mask, -1.0e4), 3).matmul(value);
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
            auxiliary_loss,
            active_experts,
        ))
    }

    fn forward_sparse_moe(
        &self,
        flat: Tensor<2>,
        layer_lora: Option<&LayerLora>,
    ) -> Result<(Tensor<2>, Tensor<1>, Vec<bool>), OctonionTransformerError> {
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
            .map_err(|_| {
                OctonionTransformerError::InvalidInput("could not read MoE routing decisions")
            })?
            .try_to_vec::<i32>()
            .map_err(|_| {
                OctonionTransformerError::InvalidInput("could not decode MoE routing decisions")
            })?;

        let experts = self.moe_extra_experts.len() + 1;
        let mut expert_token_indices = vec![Vec::<i32>::new(); experts];
        for (token_index, route) in route_values.into_iter().enumerate() {
            if route < 0 || route as usize >= experts {
                return Err(OctonionTransformerError::InvalidInput(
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
        // Compact all expert index lists after a single router readback.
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

/// Additional experts use the same compact Octonion FFN parameterization as expert zero.
#[derive(Module, Debug)]
pub struct OctonionExpert {
    pub(crate) expand: MatrixLinearModule,
    pub(crate) contract: MatrixLinearModule,
    pub(crate) activation: Gelu,
}
impl OctonionExpert {
    fn new(
        d_model: usize,
        d_ff: usize,
        device: &Device,
        matrix_kernel: MatrixKernel,
        lowrank_rank: usize,
    ) -> Result<Self, OctonionTransformerError> {
        Ok(Self {
            expand: MatrixLinearModule::new(d_model, d_ff, matrix_kernel, lowrank_rank, device)?,
            contract: MatrixLinearModule::new(d_ff, d_model, matrix_kernel, lowrank_rank, device)?,
            activation: Gelu::new(),
        })
    }
}

/// Loads legacy Octonion checkpoints and the current matrix-kernel-aware record.
pub fn load_transformer_checkpoint(
    path: impl AsRef<std::path::Path>,
    config: OctonionTransformerConfig,
    device: &Device,
    model_record_version: u32,
) -> Result<OctonionTransformer, Box<dyn std::error::Error + Send + Sync>> {
    load_transformer_checkpoint_with_matrix_kernel(
        path,
        config,
        device,
        model_record_version,
        MatrixKernel::Octonion,
        64,
    )
}

pub fn load_transformer_checkpoint_with_matrix_kernel(
    path: impl AsRef<std::path::Path>,
    config: OctonionTransformerConfig,
    device: &Device,
    model_record_version: u32,
    matrix_kernel: MatrixKernel,
    lowrank_rank: usize,
) -> Result<OctonionTransformer, Box<dyn std::error::Error + Send + Sync>> {
    if model_record_version == 3 {
        return Ok(OctonionTransformer::new_with_matrix_kernel(
            config,
            device,
            matrix_kernel,
            lowrank_rank,
        )?
        .try_load_file(path)?
        .valid());
    }
    if matrix_kernel != MatrixKernel::Octonion {
        return Err("legacy Octonion checkpoints cannot be resumed with the LowRank matrix kernel; start a new run".into());
    }
    if model_record_version != 1 && model_record_version != 2 {
        return Err(
            format!("unsupported model checkpoint record version {model_record_version}").into(),
        );
    }
    if model_record_version == 1 && config.moe_enabled {
        return Err("legacy checkpoint records cannot contain MoE experts".into());
    }

    let fresh = OctonionTransformer::new_with_matrix_kernel(
        config.clone(),
        device,
        MatrixKernel::Octonion,
        lowrank_rank,
    )?;
    let legacy = if model_record_version == 1 {
        let legacy = LegacyOctonionTransformer {
            token_embedding: fresh.token_embedding,
            position_embedding: fresh.position_embedding,
            blocks: fresh
                .blocks
                .into_iter()
                .map(|block| LegacyOctonionTransformerBlock {
                    attention_norm: block.attention_norm,
                    qkv_projection: block
                        .qkv_projection
                        .octonion
                        .expect("Octonion model has Octonion QKV"),
                    attention_output: block
                        .attention_output
                        .octonion
                        .expect("Octonion model has Octonion attention output"),
                    ffn_norm: block.ffn_norm,
                    ffn_expand: block
                        .ffn_expand
                        .octonion
                        .expect("Octonion model has Octonion FFN expand"),
                    ffn_contract: block
                        .ffn_contract
                        .octonion
                        .expect("Octonion model has Octonion FFN contract"),
                    activation: block.activation,
                })
                .collect(),
            final_norm: fresh.final_norm,
            lm_head: fresh.lm_head,
        }
        .try_load_file(path)?
        .valid();
        LegacyLoaded::V1(legacy)
    } else {
        let legacy = LegacyV2OctonionTransformer {
            token_embedding: fresh.token_embedding,
            position_embedding: fresh.position_embedding,
            blocks: fresh
                .blocks
                .into_iter()
                .map(|block| LegacyV2OctonionTransformerBlock {
                    attention_norm: block.attention_norm,
                    qkv_projection: block
                        .qkv_projection
                        .octonion
                        .expect("Octonion model has Octonion QKV"),
                    attention_output: block
                        .attention_output
                        .octonion
                        .expect("Octonion model has Octonion attention output"),
                    ffn_norm: block.ffn_norm,
                    ffn_expand: block
                        .ffn_expand
                        .octonion
                        .expect("Octonion model has Octonion FFN expand"),
                    ffn_contract: block
                        .ffn_contract
                        .octonion
                        .expect("Octonion model has Octonion FFN contract"),
                    activation: block.activation,
                    d_model: block.d_model,
                    n_heads: block.n_heads,
                    head_dim: block.head_dim,
                    moe_router: block.moe_router,
                    moe_extra_experts: block
                        .moe_extra_experts
                        .into_iter()
                        .map(|expert| LegacyV2OctonionExpert {
                            expand: expert
                                .expand
                                .octonion
                                .expect("Octonion expert has Octonion expand"),
                            contract: expert
                                .contract
                                .octonion
                                .expect("Octonion expert has Octonion contract"),
                            activation: expert.activation,
                        })
                        .collect(),
                })
                .collect(),
            final_norm: fresh.final_norm,
            lm_head: fresh.lm_head,
        }
        .try_load_file(path)?
        .valid();
        LegacyLoaded::V2(legacy)
    };

    let mut upgraded = OctonionTransformer::new_with_matrix_kernel(
        config.clone(),
        device,
        MatrixKernel::Octonion,
        lowrank_rank,
    )?;
    match legacy {
        LegacyLoaded::V1(old) => {
            upgraded.token_embedding = old.token_embedding;
            upgraded.position_embedding = old.position_embedding;
            upgraded.final_norm = old.final_norm;
            upgraded.lm_head = old.lm_head;
            upgraded.blocks = old
                .blocks
                .into_iter()
                .zip(upgraded.blocks)
                .map(|(old, current)| OctonionTransformerBlock {
                    attention_norm: old.attention_norm,
                    qkv_projection: MatrixLinearModule::from_octonion(
                        old.qkv_projection,
                        config.d_model,
                        config.d_model * 3,
                    ),
                    attention_output: MatrixLinearModule::from_octonion(
                        old.attention_output,
                        config.d_model,
                        config.d_model,
                    ),
                    ffn_norm: old.ffn_norm,
                    ffn_expand: MatrixLinearModule::from_octonion(
                        old.ffn_expand,
                        config.d_model,
                        config.d_ff,
                    ),
                    ffn_contract: MatrixLinearModule::from_octonion(
                        old.ffn_contract,
                        config.d_ff,
                        config.d_model,
                    ),
                    activation: old.activation,
                    d_model: current.d_model,
                    n_heads: current.n_heads,
                    head_dim: current.head_dim,
                    moe_router: current.moe_router,
                    moe_extra_experts: current.moe_extra_experts,
                })
                .collect();
        }
        LegacyLoaded::V2(old) => {
            upgraded.token_embedding = old.token_embedding;
            upgraded.position_embedding = old.position_embedding;
            upgraded.final_norm = old.final_norm;
            upgraded.lm_head = old.lm_head;
            upgraded.blocks = old
                .blocks
                .into_iter()
                .zip(upgraded.blocks)
                .map(|(old, current)| OctonionTransformerBlock {
                    attention_norm: old.attention_norm,
                    qkv_projection: MatrixLinearModule::from_octonion(
                        old.qkv_projection,
                        config.d_model,
                        config.d_model * 3,
                    ),
                    attention_output: MatrixLinearModule::from_octonion(
                        old.attention_output,
                        config.d_model,
                        config.d_model,
                    ),
                    ffn_norm: old.ffn_norm,
                    ffn_expand: MatrixLinearModule::from_octonion(
                        old.ffn_expand,
                        config.d_model,
                        config.d_ff,
                    ),
                    ffn_contract: MatrixLinearModule::from_octonion(
                        old.ffn_contract,
                        config.d_ff,
                        config.d_model,
                    ),
                    activation: old.activation,
                    d_model: current.d_model,
                    n_heads: current.n_heads,
                    head_dim: current.head_dim,
                    moe_router: old.moe_router,
                    moe_extra_experts: old
                        .moe_extra_experts
                        .into_iter()
                        .map(|expert| OctonionExpert {
                            expand: MatrixLinearModule::from_octonion(
                                expert.expand,
                                config.d_model,
                                config.d_ff,
                            ),
                            contract: MatrixLinearModule::from_octonion(
                                expert.contract,
                                config.d_ff,
                                config.d_model,
                            ),
                            activation: expert.activation,
                        })
                        .collect(),
                })
                .collect();
        }
    }
    Ok(upgraded.valid())
}

enum LegacyLoaded {
    V1(LegacyOctonionTransformer),
    V2(LegacyV2OctonionTransformer),
}

#[derive(Module, Debug)]
struct LegacyOctonionTransformer {
    token_embedding: Embedding,
    position_embedding: Embedding,
    blocks: Vec<LegacyOctonionTransformerBlock>,
    final_norm: RmsNorm,
    lm_head: Option<Linear>,
}
#[derive(Module, Debug)]
struct LegacyOctonionTransformerBlock {
    attention_norm: RmsNorm,
    qkv_projection: OctonionLinearModule,
    attention_output: OctonionLinearModule,
    ffn_norm: RmsNorm,
    ffn_expand: OctonionLinearModule,
    ffn_contract: OctonionLinearModule,
    activation: Gelu,
}
#[derive(Module, Debug)]
struct LegacyV2OctonionTransformer {
    token_embedding: Embedding,
    position_embedding: Embedding,
    blocks: Vec<LegacyV2OctonionTransformerBlock>,
    final_norm: RmsNorm,
    lm_head: Option<Linear>,
}
#[derive(Module, Debug)]
struct LegacyV2OctonionTransformerBlock {
    attention_norm: RmsNorm,
    qkv_projection: OctonionLinearModule,
    attention_output: OctonionLinearModule,
    ffn_norm: RmsNorm,
    ffn_expand: OctonionLinearModule,
    ffn_contract: OctonionLinearModule,
    activation: Gelu,
    #[module(skip)]
    d_model: usize,
    #[module(skip)]
    n_heads: usize,
    #[module(skip)]
    head_dim: usize,
    moe_router: Option<Linear>,
    moe_extra_experts: Vec<LegacyV2OctonionExpert>,
}
#[derive(Module, Debug)]
struct LegacyV2OctonionExpert {
    expand: OctonionLinearModule,
    contract: OctonionLinearModule,
    activation: Gelu,
}

#[cfg(test)]
mod moe_config_tests {
    use super::OctonionTransformerConfig;

    #[test]
    fn accepts_sparse_moe_configuration() {
        let mut config = OctonionTransformerConfig::debug();
        config.moe_enabled = true;
        config.moe_experts = 4;
        config.moe_start_layer = 0;
        assert!(config.validate().is_ok());
    }

    #[test]
    fn rejects_invalid_expert_count() {
        let mut config = OctonionTransformerConfig::debug();
        config.moe_enabled = true;
        config.moe_experts = 1;
        assert!(config.validate().is_err());
        config.moe_experts = 17;
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_moe_start_layer_outside_model() {
        let mut config = OctonionTransformerConfig::debug();
        config.moe_enabled = true;
        config.moe_start_layer = config.n_layers;
        assert!(config.validate().is_err());
    }
}
