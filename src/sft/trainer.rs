//! LoRA supervised fine-tuning loop. The base checkpoint is loaded read-only and
//! frozen; only adapter parameters receive gradients and are optimized.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::optim::{AdamWConfig, GradientsAccumulator, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::tensor::{Int, TensorData};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::data::wiki::{
    BOS_ID, BOS_TOKEN, EOS_ID, EOS_TOKEN, PAD_ID, PAD_TOKEN, UNK_ID, UNK_TOKEN,
};
use crate::models::generation::{
    InferenceRunConfig, load_inference_checkpoint, model_config_from_run,
};
use crate::models::transformer::LowRankTransformer;
use crate::training::TokenWeightedLoss;

use super::adapter::{
    AdapterMetadata, AdapterResult, AdapterTrainingState, ModelConfigRecord, load_lora_adapter,
    new_adapter_metadata, retain_latest_checkpoints, save_lora_adapter, sha256_file,
    update_adapter_metadata,
};
use super::dataset::{EncodedExample, SftDataset, SftRecordReader, collate_batch, encode_record};
use super::lora::{LoraAdapter, LoraConfig};
use super::masked_loss::masked_next_token_loss;

pub const SFT_RUN_FORMAT_VERSION: u32 = 1;

/// Effective optimizer-step batch remains `SftOptions::batch_size`: per-micro
/// gradients are weighted by their supervised target count so the accumulated
/// objective is the exact token-weighted mean over the whole effective batch.
/// `SftOptions::micro_batch_size` controls how many examples are processed at
/// once; `0` picks the largest size that fits the activation budget below.
const SFT_MICRO_BATCH_ACTIVATION_BUDGET_BYTES: f64 = 2.0 * 1024.0 * 1024.0 * 1024.0;

fn sft_activation_bytes_per_layer_sample(
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    seq_len: usize,
) -> f64 {
    let seq = seq_len as f64;
    let d_model = d_model as f64;
    let d_ff = d_ff as f64;
    let n_heads = n_heads as f64;
    // FFN/attention hidden temporaries plus retained causal attention tiles.
    4.0 * seq * (d_ff + d_model) * 4.0 + 1.5 * seq * seq * n_heads * 4.0
}

/// Resolves `requested` (`0` = auto) to a micro-batch size in `1..=batch_size`.
pub fn resolve_sft_micro_batch_size(
    requested: usize,
    batch_size: usize,
    n_layers: usize,
    d_model: usize,
    d_ff: usize,
    n_heads: usize,
    seq_len: usize,
) -> usize {
    let batch_size = batch_size.max(1);
    if requested > 0 {
        return requested.min(batch_size);
    }
    let per_sample = sft_activation_bytes_per_layer_sample(d_model, d_ff, n_heads, seq_len)
        * n_layers.max(1) as f64;
    if !(per_sample.is_finite() && per_sample > 0.0) {
        return 1;
    }
    (SFT_MICRO_BATCH_ACTIVATION_BUDGET_BYTES / per_sample)
        .floor()
        .clamp(1.0, batch_size as f64) as usize
}

/// Default validation cadence in optimizer steps. Validation also always runs
/// at the end of each epoch and on the final requested step, matching the
/// pretraining trainer's infrequent-validation policy.
pub const SFT_DEFAULT_VALIDATION_INTERVAL: usize = 1000;
const SFT_VALIDATION_SAMPLE_SEED: u64 = 0;

fn default_sft_validation_interval() -> usize {
    SFT_DEFAULT_VALIDATION_INTERVAL
}

#[derive(Clone, Debug)]
pub struct SftOptions {
    pub base_checkpoint: PathBuf,
    pub tokenizer: PathBuf,
    pub data: PathBuf,
    pub validation_data: Option<PathBuf>,
    pub validation_interval: usize,
    /// `0` evaluates the full validation split; otherwise the first N batches
    /// of a deterministic validation order are evaluated.
    pub validation_batches: usize,
    /// `0` uses `max_steps` directly; `> 0` trains for this many full dataset
    /// epochs and overrides `max_steps`.
    pub epochs: usize,
    /// Stop after this many validations without a new best validation loss.
    /// `0` disables early stopping; requires `validation_data`.
    pub early_stop_patience: usize,
    pub output: PathBuf,
    pub resume: Option<PathBuf>,
    pub max_steps: usize,
    pub batch_size: usize,
    /// Examples per forward/backward micro-batch; `0` selects automatically
    /// from the activation budget, up to `batch_size`.
    pub micro_batch_size: usize,
    /// Recompute layer activations during backward instead of retaining them.
    pub gradient_checkpointing: bool,
    pub max_seq_len: usize,
    pub learning_rate: f64,
    pub weight_decay: f32,
    pub beta_2: f32,
    pub grad_clip: f32,
    pub seed: u64,
    pub save_every: usize,
    pub log_every: usize,
    pub moe_aux_loss_coefficient: f32,
    pub lora: LoraConfig,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SftRunConfig {
    pub format_version: u32,
    pub base_checkpoint: String,
    pub base_model_sha256: String,
    pub base_checkpoint_identity: String,
    pub tokenizer_path: String,
    pub tokenizer_sha256: String,
    pub data_path: String,
    pub validation_data_path: Option<String>,
    #[serde(default = "default_sft_validation_interval")]
    pub validation_interval: usize,
    #[serde(default)]
    pub validation_batches: usize,
    #[serde(default)]
    pub epochs: usize,
    #[serde(default)]
    pub early_stop_patience: usize,
    pub seed: u64,
    pub batch_size: usize,
    #[serde(default)]
    pub micro_batch_size: usize,
    #[serde(default)]
    pub gradient_checkpointing: bool,
    pub max_seq_len: usize,
    pub max_steps: usize,
    pub learning_rate: f64,
    pub weight_decay: f32,
    pub beta_2: f32,
    pub grad_clip: f32,
    pub save_every: usize,
    pub log_every: usize,
    pub moe_aux_loss_coefficient: f32,
    pub lora: LoraConfig,
    pub model_config: ModelConfigRecord,
}

impl SftRunConfig {
    /// Resume compatibility: everything that defines the model, data, adapter
    /// and optimization must match, while total step budget and logging/checkpoint
    /// cadence may be extended.
    pub fn compatible_for_resume(&self, other: &Self) -> bool {
        self.format_version == other.format_version
            && self.base_checkpoint == other.base_checkpoint
            && self.base_model_sha256 == other.base_model_sha256
            && self.base_checkpoint_identity == other.base_checkpoint_identity
            && self.tokenizer_path == other.tokenizer_path
            && self.tokenizer_sha256 == other.tokenizer_sha256
            && self.data_path == other.data_path
            && self.validation_data_path == other.validation_data_path
            && self.validation_interval == other.validation_interval
            && self.validation_batches == other.validation_batches
            && self.seed == other.seed
            && self.batch_size == other.batch_size
            && self.max_seq_len == other.max_seq_len
            && self.learning_rate == other.learning_rate
            && self.weight_decay == other.weight_decay
            && self.beta_2 == other.beta_2
            && self.grad_clip == other.grad_clip
            && self.moe_aux_loss_coefficient == other.moe_aux_loss_coefficient
            && self.lora == other.lora
            && self.model_config == other.model_config
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SftSummary {
    pub completed_steps: usize,
    pub final_train_loss: Option<f64>,
    pub validation_loss: Option<f64>,
    pub validation_targets: Option<u64>,
    pub validation_batches: Option<usize>,
    pub best_validation_loss: Option<f64>,
    pub best_validation_step: Option<usize>,
    /// Early-stopped best checkpoint, or the latest checkpoint when validation
    /// never produced a best snapshot.
    pub adapter_checkpoint: String,
    pub best_checkpoint: Option<String>,
    pub early_stopped: bool,
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
    pub adapter_parameter_count: usize,
    pub lora_config: LoraConfig,
}

/// Resolves either a direct `checkpoint-NNNNNN` directory or a run directory
/// containing checkpoint subdirectories (picking the latest step).
pub fn resolve_checkpoint_dir(path: impl AsRef<Path>) -> Result<PathBuf, String> {
    let path = path.as_ref();
    if path.join("model.bpk").is_file() || path.join("model.bin").is_file() {
        return Ok(path.to_path_buf());
    }
    let mut checkpoints: Vec<PathBuf> = fs::read_dir(path)
        .map_err(|error| {
            format!(
                "could not read checkpoint directory {}: {error}",
                path.display()
            )
        })?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|candidate| {
            candidate.is_dir()
                && candidate
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("checkpoint-"))
        })
        .collect();
    checkpoints.sort();
    checkpoints.pop().ok_or_else(|| {
        format!(
            "no checkpoint-NNNNNN directory found under {}",
            path.display()
        )
    })
}

pub fn load_sft_tokenizer(
    path: impl AsRef<Path>,
    run: &InferenceRunConfig,
) -> Result<(Tokenizer, String), String> {
    let path = path.as_ref();
    let tokenizer = Tokenizer::from_file(path)
        .map_err(|error| format!("could not load tokenizer {}: {error}", path.display()))?;
    let vocab_size = tokenizer.get_vocab_size(true);
    if vocab_size != run.vocab_size {
        return Err(format!(
            "tokenizer vocabulary size {vocab_size} does not match base checkpoint vocab_size {}",
            run.vocab_size
        ));
    }
    for (token, expected) in [
        (PAD_TOKEN, PAD_ID),
        (UNK_TOKEN, UNK_ID),
        (BOS_TOKEN, BOS_ID),
        (EOS_TOKEN, EOS_ID),
    ] {
        match tokenizer.token_to_id(token) {
            Some(actual) if actual == expected => {}
            other => {
                return Err(format!(
                    "tokenizer special token {token} must have ID {expected}, got {other:?}"
                ));
            }
        }
    }
    let hash = sha256_file(path).map_err(|error| format!("tokenizer hash failed: {error}"))?;
    if let Some(expected) = run.tokenizer_sha256.as_deref() {
        if expected != hash {
            return Err(format!(
                "tokenizer checksum mismatch: base checkpoint expects {expected}, got {hash}"
            ));
        }
    }
    Ok((tokenizer, hash))
}

pub(super) fn parameter_ids<M: Module>(model: &M) -> Vec<u64> {
    #[derive(Default)]
    struct Collector {
        ids: Vec<u64>,
    }
    impl ModuleVisitor for Collector {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.ids.push(param.id.val());
        }
    }
    let mut collector = Collector::default();
    model.visit(&mut collector);
    collector.ids
}

pub(super) fn restore_parameter_ids<M: Module>(model: M, ids: &[u64]) -> Result<M, String> {
    struct Restorer<'a> {
        ids: &'a [u64],
        next: usize,
        incomplete: bool,
    }
    impl ModuleMapper for Restorer<'_> {
        fn map_float<const D: usize>(&mut self, mut param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            if let Some(id) = self.ids.get(self.next) {
                param.id = ParamId::from(*id);
            } else {
                self.incomplete = true;
            }
            self.next += 1;
            param
        }
    }
    let current = parameter_ids(&model);
    if current.len() != ids.len() {
        return Err(format!(
            "adapter checkpoint has {} parameter IDs but adapter has {}",
            ids.len(),
            current.len()
        ));
    }
    let mut sorted = ids.to_vec();
    sorted.sort_unstable();
    if sorted.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("adapter checkpoint contains duplicate parameter IDs".to_owned());
    }
    let mut restorer = Restorer {
        ids,
        next: 0,
        incomplete: false,
    };
    let model = model.map(&mut restorer);
    if restorer.incomplete || restorer.next != ids.len() {
        return Err("could not restore all adapter parameter IDs".to_owned());
    }
    Ok(model)
}

struct ParamGradientNormVisitor<'a> {
    grads: &'a GradientsParams,
    squared_norm: Option<Tensor<1>>,
    missing: usize,
}

impl ModuleVisitor for ParamGradientNormVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Some(gradient) = self.grads.get::<D>(param.id) else {
            self.missing += 1;
            return;
        };
        let squared = gradient.square().sum();
        self.squared_norm = Some(match self.squared_norm.take() {
            Some(total) => total + squared,
            None => squared,
        });
    }
}

fn adapter_gradient_norm(adapter: &LoraAdapter, grads: &GradientsParams) -> Result<f32, String> {
    let mut visitor = ParamGradientNormVisitor {
        grads,
        squared_norm: None,
        missing: 0,
    };
    adapter.visit(&mut visitor);
    if visitor.missing > 0 {
        return Err(format!(
            "{} LoRA parameters did not receive gradients",
            visitor.missing
        ));
    }
    let squared = visitor
        .squared_norm
        .ok_or("adapter has no trainable parameters")?;
    let value = squared
        .sqrt()
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|_| "gradient norm is not FP32".to_owned())?;
    value
        .first()
        .copied()
        .ok_or("gradient norm readback returned no value".to_owned())
}

struct ParamGradientScaleVisitor<'a> {
    grads: &'a mut GradientsParams,
    scale: f32,
}

impl ModuleVisitor for ParamGradientScaleVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(gradient) = self.grads.remove::<D>(param.id) {
            let scaled = gradient.mul_scalar(self.scale);
            self.grads.register::<D>(param.id, scaled);
        }
    }
}

pub(super) fn clip_adapter_gradients(
    adapter: &LoraAdapter,
    grads: &mut GradientsParams,
    max_norm: f32,
) -> Result<(f32, f32), String> {
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return Err("gradient clipping max norm must be finite and positive".to_owned());
    }
    let before = adapter_gradient_norm(adapter, grads)?;
    if before > max_norm && before > 0.0 {
        let scale = max_norm / before;
        let mut visitor = ParamGradientScaleVisitor { grads, scale };
        adapter.visit(&mut visitor);
        Ok((before, max_norm))
    } else {
        Ok((before, before))
    }
}

#[allow(clippy::too_many_arguments)]
fn load_encoded_batch(
    reader: &mut SftRecordReader,
    tokenizer: &Tokenizer,
    order: &[usize],
    start: usize,
    count: usize,
    max_seq_len: usize,
    vocab_size: usize,
) -> AdapterResult<super::dataset::SftBatch> {
    let end = start.checked_add(count).ok_or("batch range overflow")?;
    if end > order.len() {
        return Err(format!(
            "batch range {start}..{end} exceeds dataset order length {}",
            order.len()
        )
        .into());
    }
    let mut examples = Vec::with_capacity(count);
    for index in &order[start..end] {
        let record = reader.read(*index)?;
        examples.push(encode_record(
            &record,
            tokenizer,
            max_seq_len,
            vocab_size,
            BOS_ID,
            EOS_ID,
        )?);
    }
    Ok(collate_batch(&examples, PAD_ID)?)
}

#[derive(Clone, Debug, Serialize)]
struct SftValidationRecord {
    step: usize,
    epoch: u64,
    position: usize,
    loss: f64,
    perplexity: f64,
    valid_targets: u64,
    batches: usize,
    full_split: bool,
    duration_seconds: f64,
}

struct SftEvaluation {
    loss: f64,
    valid_targets: u64,
    batches: usize,
    full_split: bool,
    duration_seconds: f64,
}

fn evaluate_adapter(
    model: &LowRankTransformer,
    adapter: &LoraAdapter,
    dataset: &SftDataset,
    tokenizer: &Tokenizer,
    run_config: &SftRunConfig,
    device: &Device,
) -> AdapterResult<SftEvaluation> {
    let started = Instant::now();
    let inference_model = model.valid();
    let eval_adapter = adapter.valid();
    let mut reader = dataset.open_reader()?;
    let batch_size = run_config.batch_size.max(1);
    let full_split = run_config.validation_batches == 0;
    let mut order: Vec<usize> = if full_split {
        (0..dataset.len()).collect()
    } else {
        let mut order = dataset.shuffled_order(SFT_VALIDATION_SAMPLE_SEED, 0);
        order.truncate(
            run_config
                .validation_batches
                .saturating_mul(batch_size)
                .min(dataset.len()),
        );
        order
    };
    if order.is_empty() {
        return Err("validation dataset contains no batches".into());
    }
    let mut weighted = TokenWeightedLoss::default();
    let mut batches = 0usize;
    let mut position = 0usize;
    while position * batch_size < order.len() {
        // Avoid a trailing empty/short chunk.
        let start = position * batch_size;
        let end = (start + batch_size).min(order.len());
        if end - start < batch_size && start > 0 {
            break;
        }
        let mut examples: Vec<EncodedExample> = Vec::with_capacity(end - start);
        for index in &order[start..end] {
            let record = reader.read(*index)?;
            examples.push(encode_record(
                &record,
                tokenizer,
                run_config.max_seq_len,
                run_config.model_config.vocab_size,
                BOS_ID,
                EOS_ID,
            )?);
        }
        let batch = collate_batch(&examples, PAD_ID)?;
        if batch.valid_targets == 0 {
            return Err("validation batch has no supervised targets".into());
        }
        let input = Tensor::<2, Int>::from_data(
            TensorData::new(batch.input_ids.clone(), batch.shape()),
            device,
        );
        let labels = Tensor::<2, Int>::from_data(
            TensorData::new(batch.labels.clone(), batch.shape()),
            device,
        );
        let (logits, _) =
            inference_model.forward_with_adapter_and_aux_loss(input, Some(&eval_adapter))?;
        let loss = masked_next_token_loss(logits, labels)?;
        let value = loss
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|_| "validation loss is not FP32".to_owned())?[0];
        if !value.is_finite() {
            return Err("validation loss is non-finite".into());
        }
        weighted.add_batch_mean(value as f64, batch.valid_targets as u64)?;
        batches += 1;
        position += 1;
    }
    order.clear();
    Ok(SftEvaluation {
        loss: weighted.mean()?,
        valid_targets: weighted.target_count(),
        batches,
        full_split,
        duration_seconds: started.elapsed().as_secs_f64(),
    })
}

pub(super) fn write_metrics_line(path: &Path, value: &serde_json::Value) -> AdapterResult<()> {
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    serde_json::to_writer(&mut file, value)?;
    file.write_all(b"\n")?;
    file.flush()?;
    Ok(())
}

fn save_training_checkpoint(
    output_dir: &Path,
    step: usize,
    adapter: &LoraAdapter,
    optimizer: &ModuleOptimizer,
    metadata: &AdapterMetadata,
    training: AdapterTrainingState,
) -> AdapterResult<(PathBuf, AdapterMetadata)> {
    let directory = output_dir
        .join("adapters")
        .join(format!("adapter-{step:06}"));
    let mut metadata = metadata.clone();
    metadata.training = Some(training);
    let mut saved_metadata = save_lora_adapter(&directory, adapter, &metadata)?;
    optimizer.save(directory.join("optimizer.bpk"))?;
    let optimizer_sha = sha256_file(directory.join("optimizer.bpk"))?;
    if let Some(training) = saved_metadata.training.as_mut() {
        training.parameter_ids = parameter_ids(adapter);
        training.optimizer_sha256 = Some(optimizer_sha);
    }
    update_adapter_metadata(&directory, &saved_metadata)?;
    Ok((directory, saved_metadata))
}

fn save_best_training_checkpoint(
    output_dir: &Path,
    step: usize,
    adapter: &LoraAdapter,
    optimizer: &ModuleOptimizer,
    metadata: &AdapterMetadata,
    training: AdapterTrainingState,
) -> AdapterResult<PathBuf> {
    let directory = output_dir.join("best").join(format!("adapter-{step:06}"));
    let mut metadata = metadata.clone();
    metadata.training = Some(training);
    let mut saved_metadata = save_lora_adapter(&directory, adapter, &metadata)?;
    optimizer.save(directory.join("optimizer.bpk"))?;
    let optimizer_sha = sha256_file(directory.join("optimizer.bpk"))?;
    if let Some(training) = saved_metadata.training.as_mut() {
        training.parameter_ids = parameter_ids(adapter);
        training.optimizer_sha256 = Some(optimizer_sha);
    }
    update_adapter_metadata(&directory, &saved_metadata)?;
    retain_latest_checkpoints(output_dir.join("best"), "adapter-", 1)?;
    Ok(directory)
}

fn restore_best_sft_checkpoint(output_dir: &Path) -> Option<((usize, f64), String)> {
    let content = fs::read_to_string(output_dir.join("metrics.jsonl")).ok()?;
    let mut best: Option<(usize, f64)> = None;
    for line in content.lines() {
        let Ok(row) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let Some(step) = row.get("step").and_then(|value| value.as_u64()) else {
            continue;
        };
        let Ok(step) = usize::try_from(step) else {
            continue;
        };
        let Some(loss) = row
            .get("validation_loss")
            .and_then(|value| value.as_f64())
            .filter(|loss| loss.is_finite())
        else {
            continue;
        };
        if best.as_ref().is_none_or(|(_, current)| loss < *current) {
            best = Some((step, loss));
        }
    }
    let (step, loss) = best?;
    let directory = output_dir.join("best").join(format!("adapter-{step:06}"));
    if directory.join("adapter.json").is_file() && directory.join("optimizer.bpk").is_file() {
        Some(((step, loss), directory.display().to_string()))
    } else {
        None
    }
}

pub fn train_sft(options: SftOptions) -> AdapterResult<SftSummary> {
    if options.epochs == 0 && options.max_steps == 0 {
        return Err("either epochs or max_steps must be positive".into());
    }
    if options.early_stop_patience > 0 && options.validation_data.is_none() {
        return Err("early_stop_patience requires validation_data".into());
    }
    if options.batch_size == 0 {
        return Err("batch_size must be positive".into());
    }
    if options.micro_batch_size > options.batch_size {
        return Err(format!(
            "micro_batch_size must be 0 (auto) or in 1..={}",
            options.batch_size
        )
        .into());
    }
    if options.save_every == 0 {
        return Err("save_every must be positive".into());
    }
    if !options.learning_rate.is_finite() || options.learning_rate <= 0.0 {
        return Err("learning_rate must be finite and positive".into());
    }
    if !options.weight_decay.is_finite() || options.weight_decay < 0.0 {
        return Err("weight_decay must be finite and nonnegative".into());
    }
    if !options.beta_2.is_finite() || !(0.0..1.0).contains(&options.beta_2) {
        return Err("beta_2 must be in [0, 1)".to_owned().into());
    }
    if !options.grad_clip.is_finite() || options.grad_clip <= 0.0 {
        return Err("grad_clip must be finite and positive".into());
    }
    if options.validation_interval == 0 {
        return Err("validation_interval must be positive".into());
    }
    options.lora.validate()?;

    // Gradient checkpointing trades recomputation for memory. It stays
    // optional because the uncached block path already bounds attention memory
    // and recomputation is slow; enable it when activation memory is tight.
    let device = if options.gradient_checkpointing {
        Device::cuda(0).autodiff().gradient_checkpointing()
    } else {
        Device::cuda(0).autodiff()
    };
    let checkpoint_dir = resolve_checkpoint_dir(&options.base_checkpoint)?;
    let base_checkpoint = load_inference_checkpoint(&checkpoint_dir, &device)?;
    let base_run = base_checkpoint.run.clone();
    let base_model_sha256 = base_checkpoint.model_sha256.clone();
    let base_identity = base_checkpoint.checkpoint_identity.clone();
    let model_config = model_config_from_run(&base_run);
    model_config.validate()?;
    let max_model_seq_len = model_config.seq_len;
    let max_seq_len = if options.max_seq_len == 0 {
        max_model_seq_len
    } else {
        options.max_seq_len
    };
    if max_seq_len < 3 || max_seq_len > max_model_seq_len {
        return Err(format!("max_seq_len {max_seq_len} must be in 3..={max_model_seq_len}").into());
    }
    if !options.moe_aux_loss_coefficient.is_finite() || options.moe_aux_loss_coefficient < 0.0 {
        return Err("moe_aux_loss_coefficient must be finite and nonnegative".into());
    }
    let lora_config = options.lora.clone();
    lora_config.validate_for_model(&model_config)?;
    let micro_batch_size = resolve_sft_micro_batch_size(
        options.micro_batch_size,
        options.batch_size,
        model_config.n_layers,
        model_config.d_model,
        model_config.d_ff,
        model_config.n_heads,
        max_seq_len,
    );
    let base_model = base_checkpoint.model.valid();
    // Keep only the inference-mode copy on the device; dropping the loaded
    // autodiff-wrapped model avoids keeping a second set of base weights.
    drop(base_checkpoint);

    let (tokenizer, tokenizer_sha256) = load_sft_tokenizer(&options.tokenizer, &base_run)?;
    let dataset = SftDataset::index(&options.data)?;
    if dataset.len() < options.batch_size {
        return Err(format!(
            "dataset has {} records, fewer than batch_size {}",
            dataset.len(),
            options.batch_size
        )
        .into());
    }
    let validation_dataset = match options.validation_data.as_deref() {
        Some(path) => Some(SftDataset::index(path)?),
        None => None,
    };
    // Include the final partial batch so every record is trained each epoch.
    let batches_per_epoch = dataset.len().div_ceil(options.batch_size);
    if batches_per_epoch == 0 {
        return Err("dataset contains no records".into());
    }
    let total_steps = if options.epochs > 0 {
        options
            .epochs
            .checked_mul(batches_per_epoch)
            .ok_or("epoch step budget overflowed")?
    } else {
        options.max_steps
    };

    let run_config = SftRunConfig {
        format_version: SFT_RUN_FORMAT_VERSION,
        base_checkpoint: checkpoint_dir.display().to_string(),
        base_model_sha256: base_model_sha256.clone(),
        base_checkpoint_identity: base_identity.clone(),
        tokenizer_path: options.tokenizer.display().to_string(),
        tokenizer_sha256: tokenizer_sha256.clone(),
        data_path: options.data.display().to_string(),
        validation_data_path: options
            .validation_data
            .as_ref()
            .map(|path| path.display().to_string()),
        validation_interval: options.validation_interval,
        validation_batches: options.validation_batches,
        epochs: options.epochs,
        early_stop_patience: options.early_stop_patience,
        seed: options.seed,
        batch_size: options.batch_size,
        micro_batch_size,
        gradient_checkpointing: options.gradient_checkpointing,
        max_seq_len,
        max_steps: total_steps,
        learning_rate: options.learning_rate,
        weight_decay: options.weight_decay,
        beta_2: options.beta_2,
        grad_clip: options.grad_clip,
        save_every: options.save_every,
        log_every: options.log_every,
        moe_aux_loss_coefficient: options.moe_aux_loss_coefficient,
        lora: lora_config.clone(),
        model_config: ModelConfigRecord::from_config(&model_config),
    };

    fs::create_dir_all(&options.output)?;
    let run_config_path = options.output.join("sft_run.json");
    if let Some(resume_dir) = options.resume.as_deref() {
        let existing: SftRunConfig = serde_json::from_slice(&fs::read(&run_config_path)?)?;
        if !existing.compatible_for_resume(&run_config) {
            return Err(format!(
                "resume run config in {} does not match current options",
                run_config_path.display()
            )
            .into());
        }
        fs::write(&run_config_path, serde_json::to_vec_pretty(&run_config)?)?;
        if !resume_dir.join("adapter.json").is_file() || !resume_dir.join("optimizer.bpk").is_file()
        {
            return Err(format!(
                "resume adapter directory {} must contain adapter.json, adapter.bin, and optimizer.bpk",
                resume_dir.display()
            )
            .into());
        }
    } else {
        if run_config_path.exists() {
            return Err(format!(
                "output {} already contains sft_run.json; pass --resume to continue",
                options.output.display()
            )
            .into());
        }
        {
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&run_config_path)?;
            serde_json::to_writer_pretty(std::io::BufWriter::new(file), &run_config)?;
        }
    }

    let (mut adapter, mut metadata, mut completed_steps, mut epoch, mut position, mut optimizer) =
        if let Some(resume_dir) = options.resume.as_deref() {
            let (loaded, loaded_metadata) =
                load_lora_adapter(resume_dir, Some(&model_config), &device)?;
            loaded_metadata.validate_base_identity(&base_model_sha256, Some(&tokenizer_sha256))?;
            let training = loaded_metadata
                .training
                .clone()
                .ok_or("resume adapter checkpoint has no training state")?;
            if training.parameter_ids.is_empty() {
                return Err("resume adapter checkpoint has no parameter IDs".into());
            }
            let adapter = restore_parameter_ids(loaded, &training.parameter_ids)?;
            let adapter = adapter.train();
            let optimizer = ModuleOptimizer::from(
                AdamWConfig::new()
                    .with_beta_2(options.beta_2)
                    .with_weight_decay(options.weight_decay)
                    .build(),
            )
            .load(resume_dir.join("optimizer.bpk"))
            .map_err(|error| format!("could not load adapter optimizer state: {error}"))?;
            (
                adapter,
                loaded_metadata,
                training.completed_steps,
                training.next_epoch,
                training.next_position,
                optimizer,
            )
        } else {
            let adapter =
                LoraAdapter::new(lora_config.clone(), model_config.clone(), &device)?.train();
            let metadata = new_adapter_metadata(
                base_model_sha256.clone(),
                Some(base_identity.clone()),
                Some(tokenizer_sha256.clone()),
                &model_config,
                lora_config.clone(),
                &adapter,
            );
            let optimizer = ModuleOptimizer::from(
                AdamWConfig::new()
                    .with_beta_2(options.beta_2)
                    .with_weight_decay(options.weight_decay)
                    .build(),
            );
            (adapter, metadata, 0usize, 0u64, 0usize, optimizer)
        };

    if position >= batches_per_epoch {
        return Err("resume batch position is outside the current dataset epoch".into());
    }

    let mut reader = dataset.open_reader()?;
    let metrics_path = options.output.join("metrics.jsonl");
    let mut current_order = dataset.shuffled_order(options.seed, epoch);
    let mut final_train_loss: Option<f64> = None;
    let mut last_checkpoint = options
        .resume
        .as_ref()
        .map(|path| path.display().to_string())
        .unwrap_or_default();
    let mut last_saved_step = completed_steps;
    let mut trained_target_tokens = 0u64;
    let mut training_seconds = 0.0f64;
    let mut last_validation: Option<(f64, u64, usize)> = None;
    let mut best_validation: Option<(usize, f64)> = None;
    let mut best_checkpoint: Option<String> = None;
    if options.resume.is_some() {
        if let Some((validation, checkpoint)) = restore_best_sft_checkpoint(&options.output) {
            best_validation = Some(validation);
            best_checkpoint = Some(checkpoint);
        }
    }
    let mut validations_without_improvement = 0usize;
    let mut early_stopped = false;
    let started = Instant::now();

    println!(
        "SFT LoRA: base={} params={} lora_rank={} alpha={} targets={:?} layers={:?} steps={} epochs={} early_stop_patience={} batch={} micro_batch={} checkpointing={} seq_len={} lr={} seed={} validation_interval={} validation_batches={} (0=full)",
        checkpoint_dir.display(),
        adapter.parameter_count(),
        lora_config.rank,
        lora_config.alpha,
        lora_config.target_modules,
        lora_config.target_layers,
        total_steps,
        options.epochs,
        options.early_stop_patience,
        options.batch_size,
        micro_batch_size,
        options.gradient_checkpointing,
        max_seq_len,
        options.learning_rate,
        options.seed,
        options.validation_interval,
        options.validation_batches
    );

    while completed_steps < total_steps {
        let step_started = Instant::now();
        let step_base = position
            .checked_mul(options.batch_size)
            .ok_or("batch position overflow")?;
        let batch_records = dataset
            .len()
            .saturating_sub(step_base)
            .min(options.batch_size);
        if batch_records == 0 {
            return Err("SFT batch position is outside the dataset epoch".into());
        }
        let micro_batch_count = batch_records.div_ceil(micro_batch_size);
        let mut micro_batches = Vec::with_capacity(micro_batch_count);
        for micro in 0..micro_batch_count {
            let offset = micro * micro_batch_size;
            let count = micro_batch_size.min(batch_records - offset);
            micro_batches.push(load_encoded_batch(
                &mut reader,
                &tokenizer,
                &current_order,
                step_base + offset,
                count,
                max_seq_len,
                model_config.vocab_size,
            )?);
        }
        let total_valid_targets: usize =
            micro_batches.iter().map(|batch| batch.valid_targets).sum();
        if total_valid_targets == 0 {
            return Err(format!(
                "SFT batch at step {} has no supervised targets",
                completed_steps + 1
            )
            .into());
        }
        let seq_len = micro_batches
            .iter()
            .map(|batch| batch.seq_len)
            .max()
            .unwrap_or(0);

        let mut accumulator = GradientsAccumulator::<LoraAdapter>::new();
        let mut weighted_loss_sum = 0.0f64;
        for batch in &micro_batches {
            if batch.valid_targets == 0 {
                continue;
            }
            let weight = batch.valid_targets as f64 / total_valid_targets as f64;
            // Keep each micro-batch graph scoped so its activations are freed
            // before the next forward pass.
            let (loss_value, loss) = {
                let input = Tensor::<2, Int>::from_data(
                    TensorData::new(batch.input_ids.clone(), batch.shape()),
                    &device,
                );
                let labels = Tensor::<2, Int>::from_data(
                    TensorData::new(batch.labels.clone(), batch.shape()),
                    &device,
                );
                let (logits, auxiliary_loss) =
                    base_model.forward_with_adapter_and_aux_loss(input, Some(&adapter))?;
                let loss = masked_next_token_loss(logits, labels)?
                    + auxiliary_loss.mul_scalar(options.moe_aux_loss_coefficient);
                let loss_value = loss
                    .clone()
                    .into_data()
                    .try_to_vec::<f32>()
                    .map_err(|_| "training loss is not FP32".to_owned())?[0];
                if !loss_value.is_finite() {
                    return Err(
                        format!("non-finite SFT loss at step {}", completed_steps + 1).into(),
                    );
                }
                (loss_value, loss)
            };
            weighted_loss_sum += loss_value as f64 * weight;
            let weighted_loss = loss.mul_scalar(weight as f32);
            let grads = weighted_loss.backward();
            let grad_params = GradientsParams::from_grads(grads, &adapter);
            accumulator.accumulate(&adapter, grad_params);
        }
        drop(micro_batches);
        let loss_value = weighted_loss_sum as f32;

        let mut grad_params = accumulator.grads();
        let (grad_norm_before, grad_norm_after) =
            clip_adapter_gradients(&adapter, &mut grad_params, options.grad_clip)?;
        let next_adapter = optimizer.step(options.learning_rate, adapter, grad_params);
        adapter = next_adapter.train();

        completed_steps += 1;
        final_train_loss = Some(loss_value as f64);
        let duration = step_started.elapsed().as_secs_f64();
        training_seconds += duration;
        trained_target_tokens = trained_target_tokens
            .checked_add(total_valid_targets as u64)
            .ok_or("cumulative SFT target count overflowed")?;
        let targets_per_second = trained_target_tokens as f64 / training_seconds.max(1e-9);

        let end_of_epoch = position + 1 >= batches_per_epoch;
        let mut stop_early = false;
        let validation_due = validation_dataset.is_some()
            && (completed_steps % options.validation_interval == 0
                || end_of_epoch
                || completed_steps == total_steps);
        let mut validation_record: Option<SftValidationRecord> = None;
        if validation_due {
            if let Some(validation) = validation_dataset.as_ref() {
                let evaluation = evaluate_adapter(
                    &base_model,
                    &adapter,
                    validation,
                    &tokenizer,
                    &run_config,
                    &device,
                )?;
                last_validation = Some((
                    evaluation.loss,
                    evaluation.valid_targets,
                    evaluation.batches,
                ));
                if best_validation
                    .as_ref()
                    .is_none_or(|(_, best)| evaluation.loss < *best)
                {
                    best_validation = Some((completed_steps, evaluation.loss));
                    validations_without_improvement = 0;
                    let next_epoch = if position + 1 >= batches_per_epoch {
                        epoch + 1
                    } else {
                        epoch
                    };
                    let next_position = if position + 1 >= batches_per_epoch {
                        0
                    } else {
                        position + 1
                    };
                    let training = AdapterTrainingState {
                        completed_steps,
                        next_epoch,
                        next_position,
                        parameter_ids: parameter_ids(&adapter),
                        optimizer_sha256: None,
                    };
                    let best_dir = save_best_training_checkpoint(
                        &options.output,
                        completed_steps,
                        &adapter,
                        &optimizer,
                        &metadata,
                        training,
                    )?;
                    best_checkpoint = Some(best_dir.display().to_string());
                } else {
                    validations_without_improvement += 1;
                }
                if options.early_stop_patience > 0
                    && validations_without_improvement >= options.early_stop_patience
                {
                    stop_early = true;
                }
                println!(
                    "step {}/{} validation: loss={:.6} perplexity={:.3} targets={} batches={} full_split={} {:.2}s",
                    completed_steps,
                    total_steps,
                    evaluation.loss,
                    evaluation.loss.exp(),
                    evaluation.valid_targets,
                    evaluation.batches,
                    evaluation.full_split,
                    evaluation.duration_seconds
                );
                validation_record = Some(SftValidationRecord {
                    step: completed_steps,
                    epoch,
                    position,
                    loss: evaluation.loss,
                    perplexity: evaluation.loss.exp(),
                    valid_targets: evaluation.valid_targets,
                    batches: evaluation.batches,
                    full_split: evaluation.full_split,
                    duration_seconds: evaluation.duration_seconds,
                });
            }
        }
        let metric = serde_json::json!({
            "step": completed_steps,
            "epoch": epoch,
            "position": position,
            "train_loss": loss_value,
            "grad_norm_before_clip": grad_norm_before,
            "grad_norm_after_clip": grad_norm_after,
            "learning_rate": options.learning_rate,
            "valid_targets": total_valid_targets,
            "targets_per_second": targets_per_second,
            "seq_len": seq_len,
            "step_seconds": duration,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "validation_loss": validation_record.as_ref().map(|record| record.loss),
            "validation_perplexity": validation_record.as_ref().map(|record| record.perplexity),
            "validation_targets": validation_record.as_ref().map(|record| record.valid_targets),
            "validation_batches": validation_record.as_ref().map(|record| record.batches),
            "validation_full_split": validation_record.as_ref().map(|record| record.full_split),
            "validation_duration_seconds": validation_record.as_ref().map(|record| record.duration_seconds),
        });
        write_metrics_line(&metrics_path, &metric)?;
        if completed_steps % options.log_every.max(1) == 0 || completed_steps == total_steps {
            println!(
                "step {}/{} loss={:.6} grad_norm={:.4} targets={} seq={} {:.3}s",
                completed_steps,
                total_steps,
                loss_value,
                grad_norm_before,
                total_valid_targets,
                seq_len,
                duration
            );
        }

        position += 1;
        if position >= batches_per_epoch {
            position = 0;
            epoch += 1;
            current_order = dataset.shuffled_order(options.seed, epoch);
        }

        if completed_steps % options.save_every == 0 || completed_steps == total_steps {
            let training = AdapterTrainingState {
                completed_steps,
                next_epoch: epoch,
                next_position: position,
                parameter_ids: parameter_ids(&adapter),
                optimizer_sha256: None,
            };
            let (dir, saved_metadata) = save_training_checkpoint(
                &options.output,
                completed_steps,
                &adapter,
                &optimizer,
                &metadata,
                training,
            )?;
            metadata = saved_metadata;
            last_checkpoint = dir.display().to_string();
            last_saved_step = completed_steps;
            retain_latest_checkpoints(options.output.join("adapters"), "adapter-", 2)?;
        }
        if stop_early {
            early_stopped = true;
            println!(
                "early stop at step {}: no validation improvement for {} checks",
                completed_steps, validations_without_improvement
            );
            break;
        }
    }

    if let Some(validation) = validation_dataset.as_ref() {
        if last_validation.is_none() {
            let evaluation = evaluate_adapter(
                &base_model,
                &adapter,
                validation,
                &tokenizer,
                &run_config,
                &device,
            )?;
            println!(
                "step {}/{} validation: loss={:.6} perplexity={:.3} targets={} batches={} full_split={} {:.2}s",
                completed_steps,
                total_steps,
                evaluation.loss,
                evaluation.loss.exp(),
                evaluation.valid_targets,
                evaluation.batches,
                evaluation.full_split,
                evaluation.duration_seconds
            );
            last_validation = Some((
                evaluation.loss,
                evaluation.valid_targets,
                evaluation.batches,
            ));
            if best_validation
                .as_ref()
                .is_none_or(|(_, best)| evaluation.loss < *best)
            {
                best_validation = Some((completed_steps, evaluation.loss));
                let training = AdapterTrainingState {
                    completed_steps,
                    next_epoch: epoch,
                    next_position: position,
                    parameter_ids: parameter_ids(&adapter),
                    optimizer_sha256: None,
                };
                let best_dir = save_best_training_checkpoint(
                    &options.output,
                    completed_steps,
                    &adapter,
                    &optimizer,
                    &metadata,
                    training,
                )?;
                best_checkpoint = Some(best_dir.display().to_string());
            }
            write_metrics_line(
                &metrics_path,
                &serde_json::json!({
                    "step": completed_steps,
                    "epoch": epoch,
                    "position": position,
                    "validation_loss": evaluation.loss,
                    "validation_perplexity": evaluation.loss.exp(),
                    "validation_targets": evaluation.valid_targets,
                    "validation_batches": evaluation.batches,
                    "validation_full_split": evaluation.full_split,
                    "validation_duration_seconds": evaluation.duration_seconds,
                    "elapsed_seconds": started.elapsed().as_secs_f64(),
                }),
            )?;
        }
    }
    let (validation_loss, validation_targets) = last_validation
        .map(|(loss, targets, _)| (Some(loss), Some(targets)))
        .unwrap_or((None, None));
    let validation_batches = last_validation.map(|(_, _, batches)| batches);

    if completed_steps > last_saved_step {
        let training = AdapterTrainingState {
            completed_steps,
            next_epoch: epoch,
            next_position: position,
            parameter_ids: parameter_ids(&adapter),
            optimizer_sha256: None,
        };
        let (dir, _) = save_training_checkpoint(
            &options.output,
            completed_steps,
            &adapter,
            &optimizer,
            &metadata,
            training,
        )?;
        last_checkpoint = dir.display().to_string();
        retain_latest_checkpoints(options.output.join("adapters"), "adapter-", 2)?;
    }

    Ok(SftSummary {
        completed_steps,
        final_train_loss,
        validation_loss,
        validation_targets,
        validation_batches,
        best_validation_loss: best_validation.map(|(_, loss)| loss),
        best_validation_step: best_validation.map(|(step, _)| step),
        adapter_checkpoint: best_checkpoint
            .clone()
            .unwrap_or_else(|| last_checkpoint.clone()),
        best_checkpoint,
        early_stopped,
        base_model_sha256,
        tokenizer_sha256,
        adapter_parameter_count: adapter.parameter_count(),
        lora_config,
    })
}

#[cfg(test)]
mod tests {
    use super::SftRunConfig;

    #[test]
    fn legacy_run_config_defaults_micro_batch_and_checkpointing() {
        let legacy = r#"{
            "format_version": 1,
            "base_checkpoint": "base",
            "base_model_sha256": "base-sha",
            "base_checkpoint_identity": "identity",
            "tokenizer_path": "tokenizer.json",
            "tokenizer_sha256": "tok-sha",
            "data_path": "train.jsonl",
            "validation_data_path": "validation.jsonl",
            "validation_interval": 1000,
            "validation_batches": 32,
            "seed": 42,
            "batch_size": 8,
            "max_seq_len": 512,
            "max_steps": 2000,
            "learning_rate": 0.0002,
            "weight_decay": 0.01,
            "beta_2": 0.999,
            "grad_clip": 1.0,
            "save_every": 1000,
            "log_every": 10,
            "moe_aux_loss_coefficient": 0.0,
            "lora": {
                "rank": 8,
                "alpha": 16.0,
                "dropout": 0.05,
                "target_modules": ["q", "k", "v", "o", "ffn_expand", "ffn_contract"],
                "target_layers": null
            },
            "model_config": {
                "vocab_size": 8192,
                "d_model": 2048,
                "n_heads": 32,
                "seq_len": 512,
                "d_ff": 8192,
                "n_layers": 8,
                "pad_token_id": 0,
                "tie_weights": true,
                "moe_enabled": false,
                "moe_experts": 4,
                "moe_start_layer": 0
            }
        }"#;
        let legacy: SftRunConfig = serde_json::from_str(legacy).unwrap();
        assert_eq!(legacy.micro_batch_size, 0);
        assert!(!legacy.gradient_checkpointing);

        let mut tuned = legacy.clone();
        tuned.micro_batch_size = 2;
        tuned.gradient_checkpointing = true;
        assert!(legacy.compatible_for_resume(&tuned));
    }
}
