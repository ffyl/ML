use core::fmt;

use burn::nn::{
    Embedding, EmbeddingConfig, Gelu, Initializer, Linear, LinearConfig, RmsNorm, RmsNormConfig,
    attention::generate_autoregressive_mask, loss::CrossEntropyLoss,
};
use burn::prelude::*;
use burn::tensor::{Int, activation::softmax};

use crate::layers::octonion_module::{OctonionLinearModule, OctonionLinearModuleError};

#[derive(Clone, Debug)]
pub struct OctonionTransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub seq_len: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub pad_token_id: usize,
    pub tie_weights: bool,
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
        if self.d_model.checked_mul(3).is_none() {
            return Err(OctonionTransformerError::InvalidConfig(
                "fused QKV output dimension overflows",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum OctonionTransformerError {
    InvalidConfig(&'static str),
    InvalidInput(&'static str),
    Octonion(OctonionLinearModuleError),
}

impl fmt::Display for OctonionTransformerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid Transformer config: {message}"),
            Self::InvalidInput(message) => write!(f, "invalid Transformer input: {message}"),
            Self::Octonion(error) => write!(f, "{error}"),
        }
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
            .map(|_| OctonionTransformerBlock::new(&config, device))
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

        let device = token_ids.device();
        let position_ids =
            Tensor::<1, Int>::arange(0..seq_len as i64, &device).reshape([1, seq_len]);
        let position_ids = position_ids.repeat_dim(0, batch);
        let mut hidden =
            self.token_embedding.forward(token_ids) + self.position_embedding.forward(position_ids);
        let causal_mask = generate_autoregressive_mask(batch, seq_len, &device);

        for block in &self.blocks {
            hidden = block.forward(hidden, causal_mask.clone())?;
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
        Ok(logits)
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

#[derive(Module, Debug)]
pub struct OctonionTransformerBlock {
    pub attention_norm: RmsNorm,
    pub qkv_projection: OctonionLinearModule,
    pub attention_output: OctonionLinearModule,
    pub ffn_norm: RmsNorm,
    pub ffn_expand: OctonionLinearModule,
    pub ffn_contract: OctonionLinearModule,
    pub activation: Gelu,
    #[module(skip)]
    d_model: usize,
    #[module(skip)]
    n_heads: usize,
    #[module(skip)]
    head_dim: usize,
}

impl OctonionTransformerBlock {
    fn new(
        config: &OctonionTransformerConfig,
        device: &Device,
    ) -> Result<Self, OctonionTransformerError> {
        let head_dim = config.d_model / config.n_heads;
        Ok(Self {
            attention_norm: RmsNormConfig::new(config.d_model)
                .with_epsilon(1e-6)
                .init(device),
            qkv_projection: OctonionLinearModule::new(config.d_model, config.d_model * 3, device)?,
            attention_output: OctonionLinearModule::new(config.d_model, config.d_model, device)?,
            ffn_norm: RmsNormConfig::new(config.d_model)
                .with_epsilon(1e-6)
                .init(device),
            ffn_expand: OctonionLinearModule::new(config.d_model, config.d_ff, device)?,
            ffn_contract: OctonionLinearModule::new(config.d_ff, config.d_model, device)?,
            activation: Gelu::new(),
            d_model: config.d_model,
            n_heads: config.n_heads,
            head_dim,
        })
    }

    fn forward(
        &self,
        hidden: Tensor<3>,
        causal_mask: Tensor<3, burn::tensor::Bool>,
    ) -> Result<Tensor<3>, OctonionTransformerError> {
        let [batch, seq_len, d_model] = hidden.dims();
        let normalized = self.attention_norm.forward(hidden.clone());
        let qkv = self
            .qkv_projection
            .forward(normalized.reshape([batch * seq_len, d_model]))?
            .reshape([batch, seq_len, 3 * self.d_model]);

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
        let attention =
            self.attention_output
                .forward(attention)?
                .reshape([batch, seq_len, self.d_model]);
        let hidden = hidden + attention;

        let normalized = self.ffn_norm.forward(hidden.clone());
        let expanded = self
            .ffn_expand
            .forward(normalized.reshape([batch * seq_len, self.d_model]))?
            .reshape([batch, seq_len, 4 * self.d_model]);
        let activated = self.activation.forward(expanded);
        let contracted = self
            .ffn_contract
            .forward(activated.reshape([batch * seq_len, 4 * self.d_model]))?
            .reshape([batch, seq_len, self.d_model]);

        Ok(hidden + contracted)
    }
}
