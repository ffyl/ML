//! Projection-level LoRA adapters for OctoX Transformer projections.
//!
//! This is deliberately separate from the base model's LowRank factorized
//! architecture. Base weights are never mutated by LoRA training; each adapted
//! projection adds a low-rank residual `(alpha / rank) * dropout(x) A^T B^T`
//! where `A` is randomly initialized and `B` starts at zero so the initial
//! adapter contribution is exactly zero.

use std::collections::HashSet;

use burn::module::Param;
use burn::nn::{Dropout, DropoutConfig, Initializer};
use burn::prelude::*;
use serde::{Deserialize, Serialize};

use crate::models::transformer::LowRankTransformerConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetModule {
    Q,
    K,
    V,
    O,
    FfnExpand,
    FfnContract,
}

impl TargetModule {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q => "q",
            Self::K => "k",
            Self::V => "v",
            Self::O => "o",
            Self::FfnExpand => "ffn_expand",
            Self::FfnContract => "ffn_contract",
        }
    }

    pub const ALL: [TargetModule; 6] = [
        Self::Q,
        Self::K,
        Self::V,
        Self::O,
        Self::FfnExpand,
        Self::FfnContract,
    ];
}

/// User-facing LoRA configuration persisted in adapter checkpoints.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    pub rank: usize,
    pub alpha: f32,
    pub dropout: f64,
    pub target_modules: Vec<TargetModule>,
    /// `None` adapts every transformer layer; `Some(indices)` adapts only those.
    pub target_layers: Option<Vec<usize>>,
}

impl LoraConfig {
    pub fn default_config() -> Self {
        Self {
            rank: 8,
            alpha: 16.0,
            dropout: 0.05,
            target_modules: vec![
                TargetModule::Q,
                TargetModule::K,
                TargetModule::V,
                TargetModule::O,
                TargetModule::FfnExpand,
                TargetModule::FfnContract,
            ],
            target_layers: None,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.rank == 0 {
            return Err("LoRA rank must be positive".to_owned());
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err("LoRA alpha must be finite and nonnegative".to_owned());
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err("LoRA dropout must be in [0, 1)".to_owned());
        }
        if self.target_modules.is_empty() {
            return Err("at least one LoRA target module is required".to_owned());
        }
        let mut seen = HashSet::new();
        for target in &self.target_modules {
            if !seen.insert(*target) {
                return Err(format!(
                    "duplicate LoRA target module '{}'",
                    target.as_str()
                ));
            }
        }
        if let Some(layers) = &self.target_layers {
            if layers.is_empty() {
                return Err("LoRA target layer list cannot be empty".to_owned());
            }
            let mut seen_layers = HashSet::new();
            for layer in layers {
                if !seen_layers.insert(*layer) {
                    return Err(format!("duplicate LoRA target layer {layer}"));
                }
            }
        }
        Ok(())
    }

    pub fn scale(&self) -> f32 {
        self.alpha / self.rank as f32
    }

    pub fn applies_to_layer(&self, layer: usize) -> bool {
        self.target_layers
            .as_ref()
            .is_none_or(|layers| layers.contains(&layer))
    }

    pub fn targets(&self, target: TargetModule) -> bool {
        self.target_modules.contains(&target)
    }

    pub fn validate_for_model(&self, config: &LowRankTransformerConfig) -> Result<(), String> {
        self.validate()?;
        if let Some(layers) = &self.target_layers {
            for layer in layers {
                if *layer >= config.n_layers {
                    return Err(format!(
                        "LoRA target layer {layer} is outside model layer count {}",
                        config.n_layers
                    ));
                }
            }
        }
        let max_rank = config.d_model.min(config.d_ff).min(config.d_model);
        if self.rank > max_rank {
            return Err(format!(
                "LoRA rank {} exceeds the projection dimension limit {max_rank}",
                self.rank
            ));
        }
        Ok(())
    }

    /// Parses comma-separated CLI target names. Aliases expand to canonical
    /// modules: `attention` -> q,k,v,o; `ffn` -> ffn_expand,ffn_contract;
    /// `qkv` -> q,k,v; `all` -> q,k,v,o,ffn_expand,ffn_contract.
    pub fn parse_targets(raw: &[String]) -> Result<Vec<TargetModule>, String> {
        let mut targets = Vec::new();
        for item in raw {
            for token in item
                .split(',')
                .map(|value| value.trim().to_ascii_lowercase())
                .filter(|value| !value.is_empty())
            {
                let expanded: &[TargetModule] = match token.as_str() {
                    "q" | "query" => &[TargetModule::Q],
                    "k" | "key" => &[TargetModule::K],
                    "v" | "value" => &[TargetModule::V],
                    "o" | "out" | "output" | "attention_output" => &[TargetModule::O],
                    "ffn_expand" | "up" | "ffn_up" | "w1" => &[TargetModule::FfnExpand],
                    "ffn_contract" | "down" | "ffn_down" | "w2" => &[TargetModule::FfnContract],
                    "qkv" => &[TargetModule::Q, TargetModule::K, TargetModule::V],
                    "attention" | "attn" => &[
                        TargetModule::Q,
                        TargetModule::K,
                        TargetModule::V,
                        TargetModule::O,
                    ],
                    "ffn" | "mlp" => &[TargetModule::FfnExpand, TargetModule::FfnContract],
                    "all" => &TargetModule::ALL,
                    other => {
                        return Err(format!(
                            "unknown LoRA target module '{other}'; expected q,k,v,o,ffn_expand,ffn_contract or aliases qkv,attention,ffn,all"
                        ));
                    }
                };
                for target in expanded {
                    if !targets.contains(target) {
                        targets.push(*target);
                    }
                }
            }
        }
        if targets.is_empty() {
            return Err("LoRA target module list is empty".to_owned());
        }
        Ok(targets)
    }

    pub fn parse_layers(raw: &str) -> Result<Vec<usize>, String> {
        let mut layers = Vec::new();
        for token in raw
            .split(',')
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            if let Some((start, end)) = token.split_once('-') {
                let start: usize = start
                    .parse()
                    .map_err(|_| format!("invalid layer range start '{start}'"))?;
                let end: usize = end
                    .parse()
                    .map_err(|_| format!("invalid layer range end '{end}'"))?;
                if end < start {
                    return Err(format!("invalid layer range '{token}'"));
                }
                for layer in start..=end {
                    if !layers.contains(&layer) {
                        layers.push(layer);
                    }
                }
            } else {
                let layer: usize = token
                    .parse()
                    .map_err(|_| format!("invalid layer index '{token}'"))?;
                if !layers.contains(&layer) {
                    layers.push(layer);
                }
            }
        }
        if layers.is_empty() {
            return Err("LoRA target layer list is empty".to_owned());
        }
        Ok(layers)
    }
}

/// A single adapted projection: base linear stays frozen in the model, while
/// `a` and `b` are trainable LoRA parameters.
#[derive(Module, Debug)]
pub struct LoraLinear {
    pub a: Param<Tensor<2>>,
    pub b: Param<Tensor<2>>,
    pub dropout: Dropout,
    #[module(skip)]
    pub in_features: usize,
    #[module(skip)]
    pub out_features: usize,
    #[module(skip)]
    pub rank: usize,
    #[module(skip)]
    pub scale: f32,
}

impl LoraLinear {
    pub fn new(
        in_features: usize,
        out_features: usize,
        rank: usize,
        alpha: f32,
        dropout: f64,
        device: &Device,
    ) -> Result<Self, String> {
        if in_features == 0 || out_features == 0 {
            return Err("LoRA projection dimensions must be positive".to_owned());
        }
        if rank == 0 || rank > in_features.min(out_features) {
            return Err(format!(
                "LoRA rank {rank} must be in 1..={} for projection [{in_features} -> {out_features}]",
                in_features.min(out_features)
            ));
        }
        let a = Initializer::Normal {
            mean: 0.0,
            std: 1.0 / (in_features as f64).sqrt(),
        }
        .init([rank, in_features], device);
        // B starts exactly at zero: initial adapter contribution is zero.
        let b = Initializer::Zeros.init([out_features, rank], device);
        Ok(Self {
            a,
            b,
            dropout: DropoutConfig::new(dropout).init(),
            in_features,
            out_features,
            rank,
            scale: alpha / rank as f32,
        })
    }

    pub fn parameter_count(&self) -> usize {
        self.rank * (self.in_features + self.out_features)
    }

    pub fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        let dropped = self.dropout.forward(input);
        let hidden = dropped.matmul(self.a.val().transpose());
        hidden
            .matmul(self.b.val().transpose())
            .mul_scalar(self.scale)
    }

    /// Projects `[batch * seq_len, in_features]` into aligned sequence blocks,
    /// matching the LowRank block projection layout used by the uncached
    /// training attention path. Only the small rank-sized hidden tensor is
    /// sliced; the LoRA output blocks are never sliced along the sequence.
    pub fn forward_blocks(
        &self,
        input: Tensor<2>,
        batch: usize,
        seq_len: usize,
        block_size: usize,
    ) -> Vec<Tensor<2>> {
        let [tokens, in_features] = input.dims();
        assert_eq!(tokens, batch * seq_len);
        assert_eq!(in_features, self.in_features);
        assert!(batch > 0 && seq_len > 0 && block_size > 0);
        let dropped = self.dropout.forward(input);
        let hidden = dropped
            .matmul(self.a.val().transpose())
            .reshape([batch, seq_len, self.rank]);
        let b_transposed = self.b.val().transpose();
        let mut outputs = Vec::new();
        let mut block_start = 0usize;
        while block_start < seq_len {
            let block_end = (block_start + block_size).min(seq_len);
            let block_len = block_end - block_start;
            let hidden_block = hidden
                .clone()
                .slice([0..batch, block_start..block_end, 0..self.rank])
                .reshape([batch * block_len, self.rank]);
            outputs.push(
                hidden_block
                    .matmul(b_transposed.clone())
                    .mul_scalar(self.scale),
            );
            block_start = block_end;
        }
        outputs
    }

    pub fn values(&self) -> Result<Vec<f32>, String> {
        let mut values = self
            .a
            .val()
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|_| "LoRA A parameter is not FP32".to_owned())?;
        values.extend(
            self.b
                .val()
                .into_data()
                .try_to_vec::<f32>()
                .map_err(|_| "LoRA B parameter is not FP32".to_owned())?,
        );
        Ok(values)
    }

    pub fn set_values(&mut self, values: &[f32], device: &Device) -> Result<(), String> {
        let a_len = self.rank * self.in_features;
        let b_len = self.out_features * self.rank;
        if values.len() != a_len + b_len {
            return Err(format!(
                "LoRA projection expected {} values, got {}",
                a_len + b_len,
                values.len()
            ));
        }
        self.a = Param::from_tensor(Tensor::from_data(
            TensorData::new(values[..a_len].to_vec(), [self.rank, self.in_features]),
            device,
        ));
        self.b = Param::from_tensor(Tensor::from_data(
            TensorData::new(values[a_len..].to_vec(), [self.out_features, self.rank]),
            device,
        ));
        Ok(())
    }
}

/// Per-layer LoRA slots. `None` means that projection is not adapted.
#[derive(Module, Debug, Default)]
pub struct LayerLora {
    pub q: Option<LoraLinear>,
    pub k: Option<LoraLinear>,
    pub v: Option<LoraLinear>,
    pub o: Option<LoraLinear>,
    pub ffn_expand: Option<LoraLinear>,
    pub ffn_contract: Option<LoraLinear>,
}

impl LayerLora {
    pub fn get(&self, target: TargetModule) -> Option<&LoraLinear> {
        match target {
            TargetModule::Q => self.q.as_ref(),
            TargetModule::K => self.k.as_ref(),
            TargetModule::V => self.v.as_ref(),
            TargetModule::O => self.o.as_ref(),
            TargetModule::FfnExpand => self.ffn_expand.as_ref(),
            TargetModule::FfnContract => self.ffn_contract.as_ref(),
        }
    }

    pub fn get_mut(&mut self, target: TargetModule) -> Option<&mut LoraLinear> {
        match target {
            TargetModule::Q => self.q.as_mut(),
            TargetModule::K => self.k.as_mut(),
            TargetModule::V => self.v.as_mut(),
            TargetModule::O => self.o.as_mut(),
            TargetModule::FfnExpand => self.ffn_expand.as_mut(),
            TargetModule::FfnContract => self.ffn_contract.as_mut(),
        }
    }

    pub fn set(&mut self, target: TargetModule, value: Option<LoraLinear>) {
        match target {
            TargetModule::Q => self.q = value,
            TargetModule::K => self.k = value,
            TargetModule::V => self.v = value,
            TargetModule::O => self.o = value,
            TargetModule::FfnExpand => self.ffn_expand = value,
            TargetModule::FfnContract => self.ffn_contract = value,
        }
    }

    pub fn parameter_count(&self) -> usize {
        TargetModule::ALL
            .iter()
            .filter_map(|target| self.get(*target))
            .map(LoraLinear::parameter_count)
            .sum()
    }
}

/// Complete LoRA adapter for an OctoX Transformer. All base model parameters
/// remain in `LowRankTransformer`; this module contains only adapter weights.
#[derive(Module, Debug)]
pub struct LoraAdapter {
    pub layers: Vec<LayerLora>,
    #[module(skip)]
    pub config: LoraConfig,
    #[module(skip)]
    pub model_config: LowRankTransformerConfig,
}

impl LoraAdapter {
    pub fn new(
        config: LoraConfig,
        model_config: LowRankTransformerConfig,
        device: &Device,
    ) -> Result<Self, String> {
        config.validate_for_model(&model_config)?;
        let mut layers = Vec::with_capacity(model_config.n_layers);
        for layer in 0..model_config.n_layers {
            let mut layer_lora = LayerLora::default();
            if config.applies_to_layer(layer) {
                for target in &config.target_modules {
                    let (in_features, out_features) = match target {
                        TargetModule::Q | TargetModule::K | TargetModule::V | TargetModule::O => {
                            (model_config.d_model, model_config.d_model)
                        }
                        TargetModule::FfnExpand => (model_config.d_model, model_config.d_ff),
                        TargetModule::FfnContract => (model_config.d_ff, model_config.d_model),
                    };
                    layer_lora.set(
                        *target,
                        Some(LoraLinear::new(
                            in_features,
                            out_features,
                            config.rank,
                            config.alpha,
                            config.dropout,
                            device,
                        )?),
                    );
                }
            }
            layers.push(layer_lora);
        }
        Ok(Self {
            layers,
            config,
            model_config,
        })
    }

    pub fn layer(&self, index: usize) -> Option<&LayerLora> {
        self.layers.get(index)
    }

    pub fn parameter_count(&self) -> usize {
        self.layers.iter().map(LayerLora::parameter_count).sum()
    }

    /// Deterministic tensor order: layer, target order `q,k,v,o,ffn_expand,
    /// ffn_contract`, and within each target A then B.
    pub fn values(&self) -> Result<Vec<f32>, String> {
        let mut values = Vec::with_capacity(self.parameter_count());
        for layer in &self.layers {
            for target in TargetModule::ALL {
                if let Some(linear) = layer.get(target) {
                    values.extend(linear.values()?);
                }
            }
        }
        Ok(values)
    }

    pub fn set_values(&mut self, values: &[f32], device: &Device) -> Result<(), String> {
        let expected = self.parameter_count();
        if values.len() != expected {
            return Err(format!(
                "LoRA adapter expected {expected} weights, got {}",
                values.len()
            ));
        }
        let mut cursor = 0usize;
        for layer in &mut self.layers {
            for target in TargetModule::ALL {
                if let Some(linear) = layer.get_mut(target) {
                    let len = linear.parameter_count();
                    linear.set_values(&values[cursor..cursor + len], device)?;
                    cursor += len;
                }
            }
        }
        if cursor != values.len() {
            return Err("LoRA adapter weight cursor mismatch".to_owned());
        }
        Ok(())
    }

    pub fn is_zero_delta(&self) -> Result<bool, String> {
        for layer in &self.layers {
            for target in TargetModule::ALL {
                if let Some(linear) = layer.get(target) {
                    let b = linear
                        .b
                        .val()
                        .into_data()
                        .try_to_vec::<f32>()
                        .map_err(|_| "LoRA B parameter is not FP32".to_owned())?;
                    if b.iter().any(|value| *value != 0.0) {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_config() -> LowRankTransformerConfig {
        LowRankTransformerConfig {
            vocab_size: 128,
            d_model: 32,
            n_heads: 4,
            seq_len: 16,
            d_ff: 128,
            n_layers: 2,
            pad_token_id: 0,
            tie_weights: false,
            moe_enabled: false,
            moe_experts: 4,
            moe_start_layer: 0,
        }
    }

    #[test]
    fn parses_target_aliases_and_layers() {
        let targets = LoraConfig::parse_targets(&["attention,ffn_up".to_owned()]).unwrap();
        assert_eq!(
            targets,
            vec![
                TargetModule::Q,
                TargetModule::K,
                TargetModule::V,
                TargetModule::O,
                TargetModule::FfnExpand
            ]
        );
        assert!(LoraConfig::parse_targets(&["bogus".to_owned()]).is_err());
        assert_eq!(LoraConfig::parse_layers("0,2-3").unwrap(), vec![0, 2, 3]);
        assert!(LoraConfig::parse_layers("3-1").is_err());
    }

    #[test]
    fn a_is_random_b_is_zero_and_initial_forward_delta_is_zero() {
        let _guard = crate::test_support::cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        let cfg = LoraConfig {
            rank: 4,
            alpha: 8.0,
            dropout: 0.0,
            target_modules: vec![TargetModule::Q, TargetModule::O],
            target_layers: None,
        };
        let adapter = LoraAdapter::new(cfg, model_config(), &device).unwrap();
        assert!(adapter.is_zero_delta().unwrap());
        let q = adapter.layer(0).unwrap().q.as_ref().unwrap();
        let a = q.a.val().into_data().try_to_vec::<f32>().unwrap();
        assert!(a.iter().any(|value| *value != 0.0));
        let x = Tensor::<2>::ones([3, 32], &device);
        let delta = q.forward(x).into_data().try_to_vec::<f32>().unwrap();
        assert!(delta.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn parameter_values_roundtrip_in_deterministic_order() {
        let _guard = crate::test_support::cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        let cfg = LoraConfig {
            rank: 2,
            alpha: 4.0,
            dropout: 0.0,
            target_modules: vec![TargetModule::Q, TargetModule::FfnContract],
            target_layers: Some(vec![1]),
        };
        let mut adapter = LoraAdapter::new(cfg.clone(), model_config(), &device).unwrap();
        assert_eq!(
            adapter.parameter_count(),
            1 * (2 * 32 + 32 * 2 + 2 * 128 + 32 * 2)
        );
        let values: Vec<f32> = (0..adapter.parameter_count())
            .map(|index| index as f32 * 0.01)
            .collect();
        adapter.set_values(&values, &device).unwrap();
        assert_eq!(adapter.values().unwrap(), values);
        let mut restored = LoraAdapter::new(cfg, model_config(), &device).unwrap();
        restored.set_values(&values, &device).unwrap();
        assert_eq!(restored.values().unwrap(), values);
    }
}
