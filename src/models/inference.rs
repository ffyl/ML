//! Inference-time state: KV cache, multi-token prediction (MTP) head and
//! SpeCache speculative decoding.
//!
//! SpeCache drafts up to `max_draft_tokens` with a cheap MTP head that reuses
//! the model's output projection, then verifies the whole draft in one cached
//! target forward pass. Any mismatch falls back to the target model's token,
//! so speculative decoding produces exactly the same greedy tokens as the
//! non-speculative path.

use std::error::Error;

use burn::module::Param;
use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::{Bool, Int, TensorData};
use tokenizers::Tokenizer;

use crate::models::generation::{GreedyGeneration, decode_human_readable};
use crate::models::stop_conditions::{StopMonitor, StopOptions, StopReason};
use crate::models::transformer::LowRankTransformer;
use crate::sft::lora::LoraAdapter;

type InferenceResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Debug, Default)]
pub struct KvCacheLayer {
    pub keys: Option<Tensor<4>>,
    pub values: Option<Tensor<4>>,
}

impl KvCacheLayer {
    pub fn take(&mut self) -> Option<(Tensor<4>, Tensor<4>)> {
        match (self.keys.take(), self.values.take()) {
            (Some(keys), Some(values)) => Some((keys, values)),
            _ => None,
        }
    }

    pub fn clear(&mut self) {
        self.keys = None;
        self.values = None;
    }
}

/// Per-layer autoregressive KV cache with absolute position tracking.
#[derive(Debug, Default)]
pub struct KvCache {
    pub layers: Vec<KvCacheLayer>,
}

impl KvCache {
    pub fn empty(n_layers: usize) -> Self {
        Self {
            layers: (0..n_layers).map(|_| KvCacheLayer::default()).collect(),
        }
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.clear();
        }
    }

    /// Number of cached time steps. All layers must agree on the cached length.
    pub fn past_len(&self) -> Result<usize, &'static str> {
        let mut expected: Option<usize> = None;
        for layer in &self.layers {
            match (&layer.keys, &layer.values) {
                (None, None) => {}
                (Some(keys), Some(values)) => {
                    if keys.dims() != values.dims() {
                        return Err("KV cache keys/values shapes differ");
                    }
                    let len = keys.dims()[2];
                    if let Some(expected) = expected {
                        if expected != len {
                            return Err("KV cache layers have different sequence lengths");
                        }
                    } else {
                        expected = Some(len);
                    }
                }
                _ => return Err("KV cache has only one of keys/values for a layer"),
            }
        }
        Ok(expected.unwrap_or(0))
    }

    /// Drops cached positions >= `new_len` (used to roll back rejected drafts).
    pub fn truncate(&mut self, new_len: usize) -> Result<(), &'static str> {
        for layer in &mut self.layers {
            if let (Some(keys), Some(values)) = (&layer.keys, &layer.values) {
                let [batch, heads, len, head_dim] = keys.dims();
                if new_len > len {
                    return Err("KV cache truncate length exceeds cached sequence");
                }
                if new_len < len {
                    layer.keys =
                        Some(
                            keys.clone()
                                .slice([0..batch, 0..heads, 0..new_len, 0..head_dim]),
                        );
                    layer.values =
                        Some(
                            values
                                .clone()
                                .slice([0..batch, 0..heads, 0..new_len, 0..head_dim]),
                        );
                }
            }
        }
        Ok(())
    }
}

/// Multi-token prediction head used by SpeCache. Reuses the base model's
/// output projection when available so it needs no extra checkpoint tensors.
#[derive(Module, Debug)]
pub struct MtpHead {
    pub projection: Linear,
    #[module(skip)]
    pub horizon: usize,
}

impl MtpHead {
    pub fn new(d_model: usize, vocab_size: usize, device: &Device) -> Self {
        Self {
            projection: LinearConfig::new(d_model, vocab_size)
                .with_bias(false)
                .init(device),
            horizon: 1,
        }
    }

    /// Builds an MTP head from the model's output projection. When LM weights
    /// are tied to the token embedding, the head reuses the transposed
    /// embedding matrix so drafts stay aligned with the target model instead
    /// of starting from a random projection.
    pub fn from_transformer(model: &LowRankTransformer, device: &Device) -> Self {
        let config = model.config();
        let projection = if let Some(lm_head) = model.lm_head.as_ref() {
            lm_head.clone()
        } else {
            let mut projection = LinearConfig::new(config.d_model, config.vocab_size)
                .with_bias(false)
                .init(device);
            projection.weight = Param::from_tensor(model.token_embedding.weight.val().transpose());
            projection
        };
        Self {
            projection,
            horizon: 1,
        }
    }

    pub fn forward(&self, hidden: Tensor<3>) -> Tensor<3> {
        self.projection.forward(hidden)
    }
}

/// Configuration wrapper for SpeCache speculative generation.
pub struct SpeCache<'a> {
    pub model: &'a LowRankTransformer,
    pub mtp: &'a MtpHead,
    pub max_draft_tokens: usize,
}

impl<'a> SpeCache<'a> {
    pub fn new(model: &'a LowRankTransformer, mtp: &'a MtpHead, max_draft_tokens: usize) -> Self {
        Self {
            model,
            mtp,
            max_draft_tokens: max_draft_tokens.max(1),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        adapter: Option<&LoraAdapter>,
        tokenizer: &Tokenizer,
        prompt: &str,
        max_new_tokens: usize,
        max_sequence_len: usize,
        pad_token_id: u32,
        bos_token_id: u32,
        eos_token_id: u32,
        device: &Device,
    ) -> InferenceResult<GreedyGeneration> {
        speculative_generate_with_adapter(
            self.model,
            adapter,
            self.mtp,
            self.max_draft_tokens,
            tokenizer,
            prompt,
            max_new_tokens,
            max_sequence_len,
            pad_token_id,
            bos_token_id,
            eos_token_id,
            device,
        )
    }
}

fn tensor_ids(values: &[u32], device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(
        TensorData::new(
            values.iter().map(|v| *v as i32).collect(),
            [1, values.len()],
        ),
        device,
    )
}

fn pad_mask_tensor(vocabulary_size: usize, pad_token_id: u32, device: &Device) -> Tensor<3, Bool> {
    let mut mask = vec![false; vocabulary_size];
    mask[pad_token_id as usize] = true;
    Tensor::<3, Bool>::from_data(TensorData::new(mask, [1, 1, vocabulary_size]), device)
}

fn masked_argmax(logits: Tensor<3>, pad_mask: &Tensor<3, Bool>) -> InferenceResult<u32> {
    let token = logits
        .mask_fill(pad_mask.clone(), f32::MIN)
        .argmax(2)
        .reshape([1])
        .try_into_data()?
        .try_to_vec::<i32>()?
        .first()
        .copied()
        .ok_or("greedy decoder produced no token")?;
    Ok(u32::try_from(token)?)
}

fn argmax_row_1d(row: Tensor<2>) -> InferenceResult<u32> {
    let token = row
        .argmax(1)
        .reshape([1])
        .try_into_data()?
        .try_to_vec::<i32>()?
        .first()
        .copied()
        .ok_or("argmax produced no token")?;
    Ok(u32::try_from(token)?)
}

/// Drafts `k` tokens with the MTP head starting from the last normalized
/// hidden state. This is intentionally cheap: it never runs a Transformer
/// block, only the output projection over an embedding feedback loop.
fn draft_tokens(
    model: &LowRankTransformer,
    mtp: &MtpHead,
    last_hidden: Tensor<3>,
    last_token: u32,
    k: usize,
    pad_mask: &Tensor<3, Bool>,
    pad_token_id: u32,
    device: &Device,
) -> InferenceResult<Vec<u32>> {
    let mut drafts = Vec::with_capacity(k);
    let hidden = last_hidden;
    let mut current_token = last_token;
    for index in 0..k {
        let logits = if index == 0 {
            mtp.forward(hidden.clone())
        } else {
            let token_tensor = tensor_ids(&[current_token], device);
            let embedding = model.token_embedding.forward(token_tensor);
            let normalized = model.final_norm.forward(embedding);
            mtp.forward(normalized)
        };
        let token = masked_argmax(logits, pad_mask)?;
        if token == pad_token_id {
            return Err("MTP draft selected PAD despite it being masked".into());
        }
        drafts.push(token);
        current_token = token;
    }
    Ok(drafts)
}

/// SpeCache speculative greedy decoding. Output is identical to
/// [`crate::models::generation::greedy_generate_with_adapter`] for the same
/// model/adapter because every draft is verified against target logits and
/// mismatches fall back to the target token.
#[allow(clippy::too_many_arguments)]
pub fn speculative_generate_with_adapter(
    model: &LowRankTransformer,
    adapter: Option<&LoraAdapter>,
    mtp: &MtpHead,
    max_draft_tokens: usize,
    tokenizer: &Tokenizer,
    prompt: &str,
    max_new_tokens: usize,
    max_sequence_len: usize,
    pad_token_id: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    device: &Device,
) -> InferenceResult<GreedyGeneration> {
    speculative_generate_with_adapter_with_options(
        model,
        adapter,
        mtp,
        max_draft_tokens,
        tokenizer,
        prompt,
        max_new_tokens,
        max_sequence_len,
        pad_token_id,
        bos_token_id,
        eos_token_id,
        device,
        StopOptions::default(),
    )
}

/// SpeCache greedy generation with explicit centralized stop-condition options.
#[allow(clippy::too_many_arguments)]
pub fn speculative_generate_with_adapter_with_options(
    model: &LowRankTransformer,
    adapter: Option<&LoraAdapter>,
    mtp: &MtpHead,
    max_draft_tokens: usize,
    tokenizer: &Tokenizer,
    prompt: &str,
    max_new_tokens: usize,
    max_sequence_len: usize,
    pad_token_id: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    device: &Device,
    stop_options: StopOptions,
) -> InferenceResult<GreedyGeneration> {
    let vocabulary_size = tokenizer.get_vocab_size(true);
    if vocabulary_size == 0
        || pad_token_id as usize >= vocabulary_size
        || bos_token_id as usize >= vocabulary_size
        || eos_token_id as usize >= vocabulary_size
    {
        return Err("tokenizer special-token IDs are outside its vocabulary".into());
    }
    let encoding = tokenizer.encode(prompt, false)?;
    let mut context = Vec::with_capacity(
        encoding
            .len()
            .saturating_add(max_new_tokens)
            .saturating_add(1),
    );
    context.push(bos_token_id);
    context.extend_from_slice(encoding.get_ids());
    let prompt_len = context.len();
    if prompt_len > max_sequence_len {
        return Err("encoded prompt exceeds the model's configured sequence length".into());
    }
    if max_new_tokens > max_sequence_len.saturating_sub(prompt_len) {
        return Err("requested generation exceeds the model's configured sequence length".into());
    }

    let pad_mask = pad_mask_tensor(vocabulary_size, pad_token_id, device);
    let inference_model = model.valid();
    let mut cache = KvCache::empty(inference_model.blocks.len());
    let (prefill_logits, prefill_hidden, _, _) = inference_model.forward_with_hidden_cached(
        tensor_ids(&context, device),
        adapter,
        &mut cache,
    )?;
    let [batch, sequence_length, output_vocabulary] = prefill_logits.dims();
    if batch != 1 || sequence_length != prompt_len || output_vocabulary != vocabulary_size {
        return Err("model logits do not match the inference input/tokenizer".into());
    }

    let mut target_logits_last =
        prefill_logits.slice([0..1, prompt_len - 1..prompt_len, 0..vocabulary_size]);
    let mut last_hidden =
        prefill_hidden.slice([0..1, prompt_len - 1..prompt_len, 0..model.config().d_model]);
    let mut last_token = *context.last().expect("BOS token present");
    let mut token_ids = Vec::with_capacity(max_new_tokens);
    let mut stop_reason = StopReason::MaxTokens;
    let mut monitor = StopMonitor::new(stop_options, prompt);

    while token_ids.len() < max_new_tokens {
        let remaining = max_new_tokens - token_ids.len();
        let available = max_sequence_len
            .saturating_sub(context.len())
            .saturating_sub(1);
        if available == 0 {
            break;
        }
        let draft_len = max_draft_tokens.max(1).min(remaining).min(available);
        if draft_len == 0 {
            break;
        }
        let drafts = draft_tokens(
            &inference_model,
            mtp,
            last_hidden.clone(),
            last_token,
            draft_len,
            &pad_mask,
            pad_token_id,
            device,
        )?;

        let context_before = context.len();
        let draft_tensor = tensor_ids(&drafts, device);
        let (draft_logits, _draft_hidden, _, _) =
            inference_model.forward_with_hidden_cached(draft_tensor, adapter, &mut cache)?;
        let [batch, draft_steps, vocab] = draft_logits.dims();
        if batch != 1 || draft_steps != draft_len || vocab != vocabulary_size {
            return Err("speculative target logits have unexpected dimensions".into());
        }

        // target_next[i] is the target model's greedy token for draft slot i.
        let first_target = masked_argmax(target_logits_last.clone(), &pad_mask)?;
        let mut target_next = Vec::with_capacity(draft_len);
        target_next.push(first_target);
        for index in 0..draft_len.saturating_sub(1) {
            let row = draft_logits
                .clone()
                .slice([0..1, index..index + 1, 0..vocabulary_size])
                .reshape([1, vocabulary_size])
                .mask_fill(pad_mask.clone().reshape([1, vocabulary_size]), f32::MIN);
            target_next.push(argmax_row_1d(row)?);
        }

        let mut mismatch = draft_len;
        for (index, draft) in drafts.iter().enumerate() {
            if *draft != target_next[index] {
                mismatch = index;
                break;
            }
        }

        // Candidate emitted tokens: accepted drafts plus the corrected target
        // token (mismatch) or one bonus target token (all accepted).
        let mut candidates: Vec<u32> = drafts[..mismatch].to_vec();
        let cache_candidate_count = mismatch;
        if mismatch < draft_len {
            candidates.push(target_next[mismatch]);
        } else {
            let bonus_row = draft_logits
                .clone()
                .slice([0..1, draft_len - 1..draft_len, 0..vocabulary_size])
                .mask_fill(pad_mask.clone(), f32::MIN)
                .argmax(2)
                .reshape([1])
                .try_into_data()?
                .try_to_vec::<i32>()?
                .first()
                .copied()
                .ok_or("bonus token argmax produced no token")?;
            candidates.push(u32::try_from(bonus_row)?);
        }

        // Evaluate centralized stop conditions for every candidate in order.
        let mut emitted = Vec::new();
        let mut stop_here = None;
        for token in candidates {
            if token == pad_token_id {
                return Err("PAD token selected despite being masked".into());
            }
            if token == eos_token_id {
                stop_here = Some(StopReason::Eos);
                break;
            }
            token_ids.push(token);
            let tentative_text = decode_human_readable(tokenizer, &token_ids)?;
            if let Some(reason) = monitor.observe(
                token,
                eos_token_id,
                &token_ids,
                &tentative_text,
                max_new_tokens,
            ) {
                if matches!(reason, StopReason::Whitespace | StopReason::Repeat) {
                    token_ids.pop();
                } else {
                    emitted.push(token);
                }
                stop_here = Some(reason);
                break;
            }
            emitted.push(token);
        }

        // Tokens in `emitted` that are already represented in the cache are the
        // accepted drafts prefix (up to `cache_candidate_count`). Everything
        // after that (at most the corrected/bonus token) must be fed once.
        let cached_accepted = emitted.len().min(cache_candidate_count);
        cache.truncate(context_before + cached_accepted)?;
        context.extend_from_slice(&emitted);
        last_token = *context.last().expect("context is never empty");

        if let Some(reason) = stop_here {
            stop_reason = reason;
            break;
        }
        if emitted.is_empty() || token_ids.len() >= max_new_tokens {
            stop_reason = StopReason::MaxTokens;
            break;
        }

        let uncached = &emitted[cached_accepted..];
        if !uncached.is_empty() {
            let (step_logits, step_hidden, _, _) = inference_model.forward_with_hidden_cached(
                tensor_ids(uncached, device),
                adapter,
                &mut cache,
            )?;
            let step_len = uncached.len();
            target_logits_last =
                step_logits.slice([0..1, step_len - 1..step_len, 0..vocabulary_size]);
            last_hidden =
                step_hidden.slice([0..1, step_len - 1..step_len, 0..model.config().d_model]);
            // If more than one uncached token existed (should not happen with
            // the current verification logic), draft logits for the extra
            // state are already reflected in the final step.
        }
        if token_ids.len() >= max_new_tokens {
            stop_reason = StopReason::MaxTokens;
            break;
        }
    }

    let text = decode_human_readable(tokenizer, &token_ids)?;
    Ok(GreedyGeneration {
        token_ids,
        text,
        stopped_on_eos: stop_reason == StopReason::Eos,
        stop_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use tokenizers::Tokenizer;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;

    use crate::data::wiki::{BOS_ID, BOS_TOKEN, EOS_ID, EOS_TOKEN, PAD_ID, PAD_TOKEN, UNK_TOKEN};
    use crate::models::generation::{
        greedy_generate_with_adapter, greedy_generate_with_adapter_cached,
    };
    use crate::models::transformer::LowRankTransformerConfig;
    use crate::sft::lora::{LoraAdapter, LoraConfig, TargetModule};

    fn test_tokenizer(name: &str) -> Tokenizer {
        let vocab_tokens = [
            PAD_TOKEN,
            UNK_TOKEN,
            BOS_TOKEN,
            EOS_TOKEN,
            "hello",
            "world",
            "say",
            "answer",
            "question",
            "quick",
            "the",
            "done",
            "###",
            "Response:",
            "Instruction:",
            "Context:",
        ];
        let mut vocab = serde_json::Map::new();
        for (index, token) in vocab_tokens.iter().enumerate() {
            vocab.insert((*token).to_owned(), serde_json::json!(index as u32));
        }
        let stem = std::env::temp_dir().join(format!(
            "octox_inference_{}_tokenizer_{}",
            name,
            std::process::id()
        ));
        let vocab_path = stem.with_extension("vocab.json");
        let tokenizer_path = stem.with_extension("json");
        std::fs::write(&vocab_path, serde_json::to_vec(&vocab).unwrap()).unwrap();
        let model = WordLevel::builder()
            .files(vocab_path.to_string_lossy().to_string())
            .unk_token(UNK_TOKEN.to_owned())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace::default()));
        tokenizer.save(&tokenizer_path, true).unwrap();
        let _ = std::fs::remove_file(&vocab_path);
        let loaded = Tokenizer::from_file(&tokenizer_path).unwrap();
        let _ = std::fs::remove_file(&tokenizer_path);
        assert_eq!(loaded.get_vocab_size(true), 16);
        loaded
    }

    fn test_config() -> LowRankTransformerConfig {
        LowRankTransformerConfig {
            vocab_size: 16,
            d_model: 8,
            n_heads: 2,
            seq_len: 16,
            d_ff: 32,
            n_layers: 2,
            pad_token_id: PAD_ID as usize,
            tie_weights: false,
            moe_enabled: false,
            moe_experts: 2,
            moe_start_layer: 0,
        }
    }

    fn ids(values: &[u32], device: &Device) -> Tensor<2, Int> {
        Tensor::<2, Int>::from_data(
            TensorData::new(
                values.iter().map(|value| *value as i32).collect(),
                [1, values.len()],
            ),
            device,
        )
    }

    #[test]
    fn kv_cache_matches_full_forward_incrementally() {
        let _guard = crate::test_support::cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0);
        device.seed(0x4b56);
        let model = LowRankTransformer::new(test_config(), &device)
            .unwrap()
            .valid();
        let tokens = ids(&[2, 4, 5, 6, 7], &device);
        let full = model.forward(tokens.clone()).unwrap();
        let full_values = full
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("full logits");

        let mut full_cache = KvCache::empty(model.blocks.len());
        let (cached_full, _, _, _) = model
            .forward_with_hidden_cached(tokens.clone(), None, &mut full_cache)
            .unwrap();
        assert_eq!(full_cache.past_len().unwrap(), 5);
        let cached_full_values = cached_full
            .into_data()
            .try_to_vec::<f32>()
            .expect("cached logits");
        assert!(
            full_values
                .iter()
                .zip(&cached_full_values)
                .all(|(a, b)| (a - b).abs() < 1e-5)
        );

        let mut cache = KvCache::empty(model.blocks.len());
        for (position, token) in [2u32, 4, 5, 6, 7].into_iter().enumerate() {
            let (step_logits, _, _, _) = model
                .forward_with_hidden_cached(ids(&[token], &device), None, &mut cache)
                .unwrap();
            assert_eq!(cache.past_len().unwrap(), position + 1);
            assert_eq!(step_logits.dims(), [1, 1, 16]);
            let step_values = step_logits
                .into_data()
                .try_to_vec::<f32>()
                .expect("step logits");
            let start = position * 16;
            let expected = &full_values[start..start + 16];
            let max_diff = step_values
                .iter()
                .zip(expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 2e-4,
                "cached step {position} diverged from full forward: max_diff={max_diff:e}"
            );
        }
    }

    #[test]
    fn specache_matches_greedy_generation_with_multiple_draft_lengths_and_adapter() {
        let _guard = crate::test_support::cuda_test_lock()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0);
        device.seed(0x5becb);
        let tokenizer = test_tokenizer("specache");

        for tied in [false, true] {
            let mut config = test_config();
            config.tie_weights = tied;
            let model = LowRankTransformer::new(config.clone(), &device)
                .unwrap()
                .valid();
            let mtp = MtpHead::from_transformer(&model, &device);
            let lora = LoraConfig {
                rank: 2,
                alpha: 4.0,
                dropout: 0.0,
                target_modules: vec![
                    TargetModule::Q,
                    TargetModule::K,
                    TargetModule::V,
                    TargetModule::O,
                    TargetModule::FfnExpand,
                    TargetModule::FfnContract,
                ],
                target_layers: None,
            };
            lora.validate_for_model(&config).unwrap();
            let adapter = LoraAdapter::new(lora, config, &device).unwrap().valid();
            let adapter_values: Vec<f32> = (0..adapter.parameter_count())
                .map(|index| ((index % 13) as f32 - 6.0) * 0.02)
                .collect();
            let mut adapter = adapter;
            adapter.set_values(&adapter_values, &device).unwrap();

            for (label, adapter) in [("base", None), ("lora", Some(&adapter))] {
                let cached = greedy_generate_with_adapter_cached(
                    &model,
                    adapter,
                    &tokenizer,
                    "hello world",
                    8,
                    16,
                    PAD_ID,
                    BOS_ID,
                    EOS_ID,
                    &device,
                )
                .unwrap();
                assert!(
                    !cached.token_ids.is_empty(),
                    "tied={tied} {label}: test model unexpectedly emitted EOS immediately"
                );
                let default_path = greedy_generate_with_adapter(
                    &model,
                    adapter,
                    &tokenizer,
                    "hello world",
                    8,
                    16,
                    PAD_ID,
                    BOS_ID,
                    EOS_ID,
                    &device,
                )
                .unwrap();
                assert_eq!(
                    default_path.token_ids, cached.token_ids,
                    "tied={tied} {label} default SpeCache path"
                );
                assert_eq!(default_path.text, cached.text);
                assert_eq!(default_path.stopped_on_eos, cached.stopped_on_eos);
                for draft in 1usize..=5 {
                    let spec = speculative_generate_with_adapter(
                        &model,
                        adapter,
                        &mtp,
                        draft,
                        &tokenizer,
                        "hello world",
                        8,
                        16,
                        PAD_ID,
                        BOS_ID,
                        EOS_ID,
                        &device,
                    )
                    .unwrap();
                    assert_eq!(
                        spec.token_ids, cached.token_ids,
                        "tied={tied} {label} draft={draft}"
                    );
                    assert_eq!(spec.text, cached.text, "tied={tied} {label} draft={draft}");
                    assert_eq!(
                        spec.stopped_on_eos, cached.stopped_on_eos,
                        "tied={tied} {label} draft={draft}"
                    );
                }
            }
        }
    }
}
