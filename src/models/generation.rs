use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};

use burn::prelude::*;
use burn::{
    module::{ModuleVisitor, Param},
    tensor::{Bool, Int, TensorData},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::{Tokenizer, pre_tokenizers::byte_level::ByteLevel};

use crate::data::wiki::DatasetManifest;
use crate::models::inference::{
    KvCache, MtpHead, speculative_generate_with_adapter_with_options,
};
use crate::models::stop_conditions::{StopMonitor, StopOptions, StopReason};
use crate::sft::adapter::{AdapterMetadata, load_lora_adapter};
use crate::sft::lora::LoraAdapter;

use super::transformer::{LowRankTransformer, LowRankTransformerConfig};

type GenerationResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Debug, Serialize)]
pub struct GreedyGeneration {
    pub token_ids: Vec<u32>,
    pub text: String,
    pub stopped_on_eos: bool,
    pub stop_reason: StopReason,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct InferenceRunConfig {
    pub source_sha256: String,
    pub train_artifact_sha256: String,
    pub validation_artifact_sha256: String,
    #[serde(default)]
    pub manifest_sha256: Option<String>,
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    pub vocab_size: usize,
    pub d_model: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub layers: usize,
    pub sequence_length: usize,
    pub max_updates: usize,
    pub pad_token_id: u32,
    #[serde(default)]
    pub tie_weights: bool,
    #[serde(default)]
    pub moe_enabled: bool,
    #[serde(default = "default_moe_experts")]
    pub moe_experts: usize,
    #[serde(default)]
    pub moe_start_layer: usize,
    #[serde(default = "default_inference_matrix_kernel")]
    pub matrix_kernel: String,
    #[serde(default = "default_inference_lowrank_rank")]
    pub lowrank_rank: usize,
    #[serde(default)]
    pub moe_aux_loss_coefficient: f32,
    #[serde(default = "default_model_record_version")]
    pub model_record_version: u32,
    #[serde(default)]
    pub run_id: Option<String>,
}

pub struct InferenceCheckpoint {
    pub model: LowRankTransformer,
    pub run: InferenceRunConfig,
    pub checkpoint_dir: PathBuf,
    pub checkpoint_step: usize,
    pub checkpoint_identity: String,
    pub model_sha256: String,
    pub model_parameter_tensor_count: usize,
}

#[derive(Default)]
struct ParameterFiniteVisitor {
    all_finite: Option<Tensor<1, Bool>>,
    parameters: usize,
}

impl ModuleVisitor for ParameterFiniteVisitor {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let finite = param.val().is_finite().all();
        self.all_finite = Some(match self.all_finite.take() {
            Some(all_finite) => all_finite.bool_and(finite),
            None => finite,
        });
        self.parameters += 1;
    }
}

fn validate_finite_parameters(model: &LowRankTransformer) -> GenerationResult<usize> {
    let mut visitor = ParameterFiniteVisitor::default();
    model.visit(&mut visitor);
    if visitor.parameters == 0 {
        return Err("loaded checkpoint has no floating-point parameters".into());
    }
    let finite = visitor
        .all_finite
        .ok_or("loaded checkpoint parameter check produced no result")?
        .int()
        .try_into_data()?
        .try_to_vec::<i32>()?
        .first()
        .copied()
        .ok_or("loaded checkpoint parameter check returned no scalar")?;
    if finite == 0 {
        return Err("loaded checkpoint contains non-finite model parameters".into());
    }
    Ok(visitor.parameters)
}

impl InferenceCheckpoint {
    pub fn validate_dataset(
        &self,
        manifest: &DatasetManifest,
        manifest_sha256: &str,
    ) -> GenerationResult<()> {
        if self.run.source_sha256 != manifest.source_sha256
            || self.run.train_artifact_sha256 != manifest.train.artifact_sha256
            || self.run.validation_artifact_sha256 != manifest.validation.artifact_sha256
            || self.run.vocab_size != manifest.vocabulary_size
            || self.run.pad_token_id != manifest.special_tokens.pad
        {
            return Err("checkpoint run identity does not match the processed dataset".into());
        }
        if self
            .run
            .manifest_sha256
            .as_ref()
            .is_some_and(|sha| sha != manifest_sha256)
            || self
                .run
                .tokenizer_sha256
                .as_ref()
                .is_some_and(|sha| sha != &manifest.tokenizer_sha256)
        {
            return Err("checkpoint manifest/tokenizer checksum does not match".into());
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct CheckpointGenerationComparison {
    pub checkpoint_identity: String,
    pub model_sha256: String,
    pub samples: Vec<ComparedGeneration>,
}

#[derive(Debug, Serialize)]
pub struct ComparedGeneration {
    pub prompt: String,
    pub generated_text: String,
    pub generated_token_ids: Vec<u32>,
    pub stopped_on_eos: bool,
    pub stop_reason: StopReason,
}

pub fn load_inference_checkpoint(
    checkpoint_dir: impl AsRef<Path>,
    device: &Device,
) -> GenerationResult<InferenceCheckpoint> {
    let checkpoint_dir = checkpoint_dir.as_ref().canonicalize()?;
    let bpk_path = checkpoint_dir.join("model.bpk");
    let bin_path = checkpoint_dir.join("model.bin");
    let (model_path, is_offload_bin) = if bpk_path.is_file() {
        (bpk_path, false)
    } else if bin_path.is_file() {
        (bin_path, true)
    } else {
        return Err(format!(
            "model checkpoint is missing: expected {} or {}",
            bpk_path.display(),
            bin_path.display()
        )
        .into());
    };
    let run_path = checkpoint_dir
        .parent()
        .ok_or("checkpoint directory has no run directory")?
        .join("run.json");
    let run: InferenceRunConfig = serde_json::from_slice(&fs::read(&run_path)?)?;
    if run.matrix_kernel != "lowrank" {
        return Err(format!(
            "unsupported matrix kernel '{}': only LowRank checkpoints are supported",
            run.matrix_kernel
        )
        .into());
    }
    let checkpoint_name = checkpoint_dir
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("checkpoint directory name is not valid UTF-8")?;
    let checkpoint_step = checkpoint_name
        .strip_prefix("checkpoint-")
        .ok_or("checkpoint directory must be named checkpoint-NNNNNN")?
        .parse::<usize>()?;
    if checkpoint_step > run.max_updates {
        return Err("checkpoint step exceeds the configured training update target".into());
    }
    let model_config = LowRankTransformerConfig {
        vocab_size: run.vocab_size,
        d_model: run.d_model,
        n_heads: run.heads,
        seq_len: run.sequence_length,
        d_ff: run.d_ff,
        n_layers: run.layers,
        pad_token_id: run.pad_token_id as usize,
        tie_weights: run.tie_weights,
        moe_enabled: run.moe_enabled,
        moe_experts: run.moe_experts,
        moe_start_layer: run.moe_start_layer,
    };
    model_config.validate()?;
    let model = if is_offload_bin {
        crate::lowrank_offload::load_offload_checkpoint_into_transformer(
            &model_path,
            model_config,
            run.lowrank_rank,
            device,
        )?
    } else {
        super::transformer::load_transformer_checkpoint(
            &model_path,
            model_config,
            device,
            run.model_record_version,
            run.lowrank_rank,
        )?
    };
    let model_parameter_tensor_count = validate_finite_parameters(&model)?;
    let model_digest = Sha256::digest(fs::read(&model_path)?);
    let model_sha256 = model_digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let checkpoint_identity = run.run_id.as_ref().map_or_else(
        || format!("{}#step-{checkpoint_step:06}", checkpoint_dir.display()),
        |run_id| format!("{run_id}#step-{checkpoint_step:06}"),
    );

    Ok(InferenceCheckpoint {
        model,
        run,
        checkpoint_dir,
        checkpoint_step,
        checkpoint_identity,
        model_sha256,
        model_parameter_tensor_count,
    })
}

pub fn decode_human_readable(tokenizer: &Tokenizer, token_ids: &[u32]) -> GenerationResult<String> {
    let mut decoding_tokenizer = tokenizer.clone();
    if decoding_tokenizer.get_decoder().is_none() {
        let decoder = ByteLevel::new(false, true, true);
        decoding_tokenizer.with_decoder(Some(decoder));
    }
    Ok(decoding_tokenizer.decode(token_ids, true)?)
}

pub fn model_config_from_run(run: &InferenceRunConfig) -> LowRankTransformerConfig {
    LowRankTransformerConfig {
        vocab_size: run.vocab_size,
        d_model: run.d_model,
        n_heads: run.heads,
        seq_len: run.sequence_length,
        d_ff: run.d_ff,
        n_layers: run.layers,
        pad_token_id: run.pad_token_id as usize,
        tie_weights: run.tie_weights,
        moe_enabled: run.moe_enabled,
        moe_experts: run.moe_experts,
        moe_start_layer: run.moe_start_layer,
    }
}

/// Loads a LoRA adapter and verifies that it was created for this exact base
/// checkpoint and tokenizer identity.
pub fn load_adapter_for_checkpoint(
    checkpoint: &InferenceCheckpoint,
    adapter_dir: impl AsRef<Path>,
    device: &Device,
) -> GenerationResult<(LoraAdapter, AdapterMetadata)> {
    let config = model_config_from_run(&checkpoint.run);
    let (adapter, metadata) = load_lora_adapter(adapter_dir.as_ref(), Some(&config), device)?;
    metadata.validate_base_identity(
        &checkpoint.model_sha256,
        checkpoint.run.tokenizer_sha256.as_deref(),
    )?;
    Ok((adapter, metadata))
}

pub fn greedy_generate(
    model: &LowRankTransformer,
    tokenizer: &Tokenizer,
    prompt: &str,
    max_new_tokens: usize,
    max_sequence_len: usize,
    pad_token_id: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    device: &Device,
) -> GenerationResult<GreedyGeneration> {
    greedy_generate_with_adapter(
        model,
        None,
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

/// Default number of speculative draft tokens used by SpeCache.
pub const DEFAULT_SPECULATIVE_DRAFT_TOKENS: usize = 4;

/// Greedy decoding with an optional LoRA adapter. By default this uses the
/// KV-cached MTP/SpeCache speculative decoder (built from the model's own
/// output projection), which produces the exact same token stream as cached
/// non-speculative greedy decoding because every draft is verified.
pub fn greedy_generate_with_adapter(
    model: &LowRankTransformer,
    adapter: Option<&LoraAdapter>,
    tokenizer: &Tokenizer,
    prompt: &str,
    max_new_tokens: usize,
    max_sequence_len: usize,
    pad_token_id: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    device: &Device,
) -> GenerationResult<GreedyGeneration> {
    greedy_generate_with_adapter_and_options(
        model,
        adapter,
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

/// Same as [`greedy_generate_with_adapter`] with explicit stop-condition
/// options (code-mode brace completion).
#[allow(clippy::too_many_arguments)]
pub fn greedy_generate_with_adapter_and_options(
    model: &LowRankTransformer,
    adapter: Option<&LoraAdapter>,
    tokenizer: &Tokenizer,
    prompt: &str,
    max_new_tokens: usize,
    max_sequence_len: usize,
    pad_token_id: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    device: &Device,
    stop_options: StopOptions,
) -> GenerationResult<GreedyGeneration> {
    let mtp = MtpHead::from_transformer(model, device);
    speculative_generate_with_adapter_with_options(
        model,
        adapter,
        &mtp,
        DEFAULT_SPECULATIVE_DRAFT_TOKENS,
        tokenizer,
        prompt,
        max_new_tokens,
        max_sequence_len,
        pad_token_id,
        bos_token_id,
        eos_token_id,
        device,
        stop_options,
    )
}

/// Reference greedy decoding with an optional LoRA adapter, using an
/// incremental KV cache without speculative drafting: the prompt is prefilled
/// once and each new token feeds only one position. Callers should pass a
/// `.valid()` adapter so LoRA dropout is disabled during inference.
pub fn greedy_generate_with_adapter_cached(
    model: &LowRankTransformer,
    adapter: Option<&LoraAdapter>,
    tokenizer: &Tokenizer,
    prompt: &str,
    max_new_tokens: usize,
    max_sequence_len: usize,
    pad_token_id: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    device: &Device,
) -> GenerationResult<GreedyGeneration> {
    greedy_generate_with_adapter_cached_and_options(
        model,
        adapter,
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

#[allow(clippy::too_many_arguments)]
pub fn greedy_generate_with_adapter_cached_and_options(
    model: &LowRankTransformer,
    adapter: Option<&LoraAdapter>,
    tokenizer: &Tokenizer,
    prompt: &str,
    max_new_tokens: usize,
    max_sequence_len: usize,
    pad_token_id: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    device: &Device,
    stop_options: StopOptions,
) -> GenerationResult<GreedyGeneration> {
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
    if context.len() > max_sequence_len {
        return Err("encoded prompt exceeds the model's configured sequence length".into());
    }
    if max_new_tokens > max_sequence_len.saturating_sub(context.len()) {
        return Err("requested generation exceeds the model's configured sequence length".into());
    }

    let mut pad_mask = vec![false; vocabulary_size];
    pad_mask[pad_token_id as usize] = true;
    let pad_mask =
        Tensor::<3, Bool>::from_data(TensorData::new(pad_mask, [1, 1, vocabulary_size]), device);
    let inference_model = model.valid();
    let mut token_ids = Vec::with_capacity(max_new_tokens);
    let mut stop_reason = StopReason::MaxTokens;
    let mut monitor = StopMonitor::new(stop_options, prompt);

    if max_new_tokens > 0 {
        let prompt_len = context.len();
        let context_tensor = Tensor::<2, Int>::from_data(
            TensorData::new(
                context.iter().map(|token| *token as i32).collect(),
                [1, prompt_len],
            ),
            device,
        );
        let mut cache = KvCache::empty(inference_model.blocks.len());
        let (prefill_logits, _, _, _) =
            inference_model.forward_with_hidden_cached(context_tensor, adapter, &mut cache)?;
        let [batch, sequence_length, output_vocabulary] = prefill_logits.dims();
        if batch != 1 || sequence_length != prompt_len || output_vocabulary != vocabulary_size {
            return Err("model logits do not match the inference input/tokenizer".into());
        }
        let mut last_logits =
            prefill_logits.slice([0..1, prompt_len - 1..prompt_len, 0..vocabulary_size]);

        loop {
            let next_token = last_logits
                .clone()
                .mask_fill(pad_mask.clone(), f32::MIN)
                .argmax(2)
                .reshape([1])
                .try_into_data()?
                .try_to_vec::<i32>()?
                .first()
                .copied()
                .ok_or("greedy decoder produced no token")?;
            let next_token = u32::try_from(next_token)?;
            if next_token == pad_token_id {
                return Err("PAD token was selected despite being masked from generation".into());
            }
            if next_token == eos_token_id {
                stop_reason = StopReason::Eos;
                break;
            }
            token_ids.push(next_token);
            let tentative_text = decode_human_readable(tokenizer, &token_ids)?;
            if let Some(reason) = monitor.observe(
                next_token,
                eos_token_id,
                &token_ids,
                &tentative_text,
                max_new_tokens,
            ) {
                if matches!(reason, StopReason::Whitespace | StopReason::Repeat) {
                    token_ids.pop();
                }
                stop_reason = reason;
                break;
            }
            context.push(next_token);
            let step_tensor = Tensor::<2, Int>::from_data(
                TensorData::new(vec![next_token as i32], [1, 1]),
                device,
            );
            let (step_logits, _, _, _) =
                inference_model.forward_with_hidden_cached(step_tensor, adapter, &mut cache)?;
            let [batch, sequence_length, output_vocabulary] = step_logits.dims();
            if batch != 1 || sequence_length != 1 || output_vocabulary != vocabulary_size {
                return Err("cached step logits do not match the inference input".into());
            }
            last_logits = step_logits;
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

pub fn compare_fixed_prompts(
    checkpoints: &[(&str, &LowRankTransformer, usize, &str)],
    tokenizer: &Tokenizer,
    prompts: &[String],
    max_new_tokens: usize,
    pad_token_id: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    device: &Device,
) -> GenerationResult<Vec<CheckpointGenerationComparison>> {
    if checkpoints.len() < 2 {
        return Err("generation comparison requires at least two checkpoints".into());
    }
    if prompts.is_empty() {
        return Err("generation comparison requires at least one fixed prompt".into());
    }

    let mut comparisons = Vec::with_capacity(checkpoints.len());
    for (identity, model, max_sequence_len, model_sha256) in checkpoints {
        let mut samples = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let generation = greedy_generate(
                model,
                tokenizer,
                prompt,
                max_new_tokens,
                *max_sequence_len,
                pad_token_id,
                bos_token_id,
                eos_token_id,
                device,
            )?;
            samples.push(ComparedGeneration {
                prompt: prompt.clone(),
                generated_text: generation.text,
                generated_token_ids: generation.token_ids,
                stopped_on_eos: generation.stopped_on_eos,
                stop_reason: generation.stop_reason,
            });
        }
        comparisons.push(CheckpointGenerationComparison {
            checkpoint_identity: (*identity).to_owned(),
            model_sha256: (*model_sha256).to_owned(),
            samples,
        });
    }
    Ok(comparisons)
}

fn default_moe_experts() -> usize {
    4
}

fn default_model_record_version() -> u32 {
    3
}

fn default_inference_matrix_kernel() -> String {
    "lowrank".to_owned()
}
fn default_inference_lowrank_rank() -> usize {
    64
}
