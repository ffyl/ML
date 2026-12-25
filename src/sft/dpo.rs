//! Post-training Direct Preference Optimization (DPO) with LoRA.
//!
//! The base checkpoint is loaded read-only and is the backbone of the trainable
//! LoRA policy. Without `--init-adapter` the frozen reference is the base model
//! itself; with `--init-adapter` the policy starts from that adapter (for
//! example an SFT+LoRA checkpoint) and a frozen copy of the same adapter is the
//! reference model.
//! Each preference record contains `prompt`, `chosen`, and `rejected`; the
//! response-token log-probabilities are summed after masking prompt/BOS/padding
//! targets. The objective is the exact DPO loss:
//!
//! `-log sigmoid(beta * ((logp_policy_chosen - logp_policy_rejected)
//!                     - (logp_ref_chosen - logp_ref_rejected)))`

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::module::Module;
use burn::optim::{AdamWConfig, GradientsAccumulator, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::tensor::activation::{log_sigmoid, log_softmax};
use burn::tensor::{Int, TensorData};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::data::wiki::{BOS_ID, EOS_ID};
use crate::models::generation::{load_inference_checkpoint, model_config_from_run};
use crate::models::transformer::LowRankTransformer;

use super::adapter::{
    AdapterMetadata, AdapterResult, AdapterTrainingState, ModelConfigRecord, load_lora_adapter,
    new_adapter_metadata, retain_latest_checkpoints, save_lora_adapter, sha256_file,
    update_adapter_metadata,
};
use super::dataset::{EncodedExample, build_example};
use super::lora::{LoraAdapter, LoraConfig};
use super::masked_loss::IGNORE_INDEX;
use super::trainer::{
    clip_adapter_gradients, load_sft_tokenizer, parameter_ids, resolve_checkpoint_dir,
    restore_parameter_ids, write_metrics_line,
};

pub const DPO_RUN_FORMAT_VERSION: u32 = 1;
pub const DPO_CHECKPOINT_RETENTION: usize = 2;
pub const DPO_DEFAULT_VALIDATION_INTERVAL: usize = 100;

fn default_dpo_validation_interval() -> usize {
    DPO_DEFAULT_VALIDATION_INTERVAL
}

#[derive(Clone, Debug)]
pub struct DpoOptions {
    pub base_checkpoint: PathBuf,
    pub tokenizer: PathBuf,
    pub data: PathBuf,
    pub validation_data: Option<PathBuf>,
    pub validation_interval: usize,
    pub validation_batches: usize,
    pub early_stop_patience: usize,
    pub output: PathBuf,
    pub resume: Option<PathBuf>,
    pub init_adapter: Option<PathBuf>,
    /// `0` uses `max_steps` directly; `> 0` trains for this many full dataset
    /// epochs and overrides `max_steps`.
    pub epochs: usize,
    pub max_steps: usize,
    pub batch_size: usize,
    pub max_seq_len: usize,
    pub learning_rate: f64,
    pub weight_decay: f32,
    pub beta_2: f32,
    pub grad_clip: f32,
    pub seed: u64,
    pub save_every: usize,
    pub log_every: usize,
    pub dpo_beta: f32,
    pub lora: LoraConfig,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DpoRunConfig {
    pub format_version: u32,
    pub base_checkpoint: String,
    pub base_model_sha256: String,
    pub base_checkpoint_identity: String,
    pub tokenizer_path: String,
    pub tokenizer_sha256: String,
    pub data_path: String,
    #[serde(default)]
    pub validation_data_path: Option<String>,
    #[serde(default = "default_dpo_validation_interval")]
    pub validation_interval: usize,
    #[serde(default)]
    pub validation_batches: usize,
    #[serde(default)]
    pub epochs: usize,
    #[serde(default)]
    pub early_stop_patience: usize,
    pub seed: u64,
    pub batch_size: usize,
    pub max_seq_len: usize,
    pub max_steps: usize,
    pub learning_rate: f64,
    pub weight_decay: f32,
    pub beta_2: f32,
    pub grad_clip: f32,
    pub save_every: usize,
    pub log_every: usize,
    pub dpo_beta: f32,
    pub lora: LoraConfig,
    pub model_config: ModelConfigRecord,
    /// Optional initial policy/reference adapter (e.g. SFT+LoRA output).
    #[serde(default)]
    pub init_adapter: Option<String>,
    /// SHA-256 of the initial adapter weights used to freeze the reference.
    #[serde(default)]
    pub init_adapter_weights_sha256: Option<String>,
}

impl DpoRunConfig {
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
            && self.dpo_beta == other.dpo_beta
            && self.lora == other.lora
            && self.model_config == other.model_config
            && self.init_adapter == other.init_adapter
            && self.init_adapter_weights_sha256 == other.init_adapter_weights_sha256
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct DpoSummary {
    pub completed_steps: usize,
    pub final_train_loss: Option<f64>,
    pub final_dpo_accuracy: Option<f64>,
    pub final_policy_chosen_logp: Option<f64>,
    pub final_policy_rejected_logp: Option<f64>,
    pub final_reward_chosen: Option<f64>,
    pub final_reward_rejected: Option<f64>,
    pub final_reward_margin: Option<f64>,
    pub validation_loss: Option<f64>,
    pub validation_accuracy: Option<f64>,
    pub best_validation_loss: Option<f64>,
    pub best_validation_step: Option<usize>,
    /// Early-stopped best checkpoint, or the latest checkpoint when validation
    /// never produced a best snapshot.
    pub dpo_checkpoint: String,
    pub best_checkpoint: Option<String>,
    pub early_stopped: bool,
    pub init_adapter: Option<String>,
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
    pub adapter_parameter_count: usize,
    pub lora_config: LoraConfig,
    pub dpo_beta: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct PreferenceRecord {
    pub prompt: String,
    pub chosen: String,
    pub rejected: String,
}

impl PreferenceRecord {
    pub fn validate(&self, line: usize) -> Result<(), String> {
        if self.prompt.trim().is_empty() {
            return Err(format!(
                "JSONL line {line}: preference prompt must be nonempty"
            ));
        }
        if self.chosen.trim().is_empty() {
            return Err(format!(
                "JSONL line {line}: preference chosen must be nonempty"
            ));
        }
        if self.rejected.trim().is_empty() {
            return Err(format!(
                "JSONL line {line}: preference rejected must be nonempty"
            ));
        }
        Ok(())
    }
}

/// Encodes one preference pair. Prompt and responses are tokenized separately
/// so BOS, prompt, padding, and response boundaries are exactly masked.
pub fn encode_preference(
    record: &PreferenceRecord,
    tokenizer: &Tokenizer,
    max_len: usize,
    vocab_size: usize,
    bos_id: u32,
    eos_id: u32,
) -> Result<(EncodedExample, EncodedExample), String> {
    let prompt = tokenizer
        .encode(record.prompt.as_str(), false)
        .map_err(|error| format!("prompt tokenization failed: {error}"))?;
    let chosen = tokenizer
        .encode(record.chosen.as_str(), false)
        .map_err(|error| format!("chosen tokenization failed: {error}"))?;
    let rejected = tokenizer
        .encode(record.rejected.as_str(), false)
        .map_err(|error| format!("rejected tokenization failed: {error}"))?;
    for (name, ids) in [
        ("prompt", prompt.get_ids()),
        ("chosen", chosen.get_ids()),
        ("rejected", rejected.get_ids()),
    ] {
        if ids.iter().any(|id| *id as usize >= vocab_size) {
            return Err(format!(
                "tokenizer emitted {name} tokens outside the model vocabulary"
            ));
        }
    }
    let prompt_ids = prompt.get_ids();
    let chosen_example = build_example(prompt_ids, chosen.get_ids(), max_len, bos_id, eos_id)?;
    let rejected_example = build_example(prompt_ids, rejected.get_ids(), max_len, bos_id, eos_id)?;
    Ok((chosen_example, rejected_example))
}

/// Sum of log-probabilities of shifted response tokens. Labels equal to
/// [`IGNORE_INDEX`] (BOS/prompt/padding) are excluded, while response tokens
/// and EOS contribute.
pub fn masked_response_logprob(
    logits: Tensor<3>,
    labels: Tensor<2, Int>,
) -> Result<Tensor<1>, String> {
    let [batch, seq_len, vocab] = logits.dims();
    if batch == 0 || seq_len < 2 || vocab == 0 {
        return Err(
            "response log-probability requires nonempty batch, vocab, and seq_len >= 2".to_owned(),
        );
    }
    if labels.dims() != [batch, seq_len] {
        return Err(format!(
            "labels shape {:?} does not match logits batch/sequence [{batch}, {seq_len}]",
            labels.dims()
        ));
    }
    let device = logits.device();
    let positions = batch * (seq_len - 1);
    let predictions = logits
        .slice([0..batch, 0..seq_len - 1, 0..vocab])
        .reshape([positions, vocab]);
    let targets = labels.slice([0..batch, 1..seq_len]).reshape([positions]);
    let valid = targets.clone().not_equal_elem(IGNORE_INDEX as i32);
    let safe_targets = targets.mask_where(
        valid.clone().bool_not(),
        Tensor::<1, Int>::zeros([positions], &device),
    );
    let log_probabilities = log_softmax(predictions, 1);
    let gathered = log_probabilities
        .gather(1, safe_targets.reshape([positions, 1]))
        .reshape([positions]);
    let mask = valid.float();
    Ok((gathered * mask).sum())
}

/// Exact DPO objective for one preference pair.
pub fn dpo_loss(
    policy_chosen_logp: Tensor<1>,
    policy_rejected_logp: Tensor<1>,
    ref_chosen_logp: Tensor<1>,
    ref_rejected_logp: Tensor<1>,
    beta: f32,
) -> Result<Tensor<1>, String> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err("dpo beta must be finite and positive".to_owned());
    }
    if policy_chosen_logp.dims() != [1]
        || policy_rejected_logp.dims() != [1]
        || ref_chosen_logp.dims() != [1]
        || ref_rejected_logp.dims() != [1]
    {
        return Err("DPO log-probability inputs must be scalar tensors".to_owned());
    }
    let policy_log_ratio = policy_chosen_logp - policy_rejected_logp;
    let reference_log_ratio = ref_chosen_logp - ref_rejected_logp;
    let margin = (policy_log_ratio - reference_log_ratio).mul_scalar(beta);
    Ok(log_sigmoid(margin).neg())
}

struct PreferenceDataset {
    path: PathBuf,
    offsets: Vec<u64>,
}

impl PreferenceDataset {
    fn index(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)
            .map_err(|error| format!("could not open DPO JSONL {}: {error}", path.display()))?;
        let mut reader = BufReader::new(file);
        let mut offsets = Vec::new();
        let mut line = String::new();
        let mut offset = 0u64;
        loop {
            line.clear();
            let bytes = reader
                .read_line(&mut line)
                .map_err(|error| format!("could not read DPO JSONL {}: {error}", path.display()))?;
            if bytes == 0 {
                break;
            }
            if !line.trim().is_empty() {
                let record: PreferenceRecord =
                    serde_json::from_str(line.trim()).map_err(|error| {
                        format!("invalid DPO record at line {}: {error}", offsets.len() + 1)
                    })?;
                record.validate(offsets.len() + 1)?;
                offsets.push(offset);
            }
            offset += bytes as u64;
        }
        if offsets.is_empty() {
            return Err(format!(
                "DPO dataset {} contains no records",
                path.display()
            ));
        }
        Ok(Self { path, offsets })
    }

    fn len(&self) -> usize {
        self.offsets.len()
    }

    fn open_reader(&self) -> Result<PreferenceReader, String> {
        let file = File::open(&self.path).map_err(|error| {
            format!("could not open DPO JSONL {}: {error}", self.path.display())
        })?;
        Ok(PreferenceReader {
            file,
            offsets: self.offsets.clone(),
        })
    }

    fn shuffled_order(&self, seed: u64, epoch: u64) -> Vec<usize> {
        let mut state = seed
            .wrapping_add(epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(0xA076_1D64_78BD_642F);
        let mut next = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut order: Vec<usize> = (0..self.len()).collect();
        for index in (1..order.len()).rev() {
            let bound = (index as u64) + 1;
            let swap_index = (next() % bound) as usize;
            order.swap(index, swap_index);
        }
        order
    }
}

struct PreferenceReader {
    file: File,
    offsets: Vec<u64>,
}

impl PreferenceReader {
    fn read(&mut self, index: usize) -> Result<PreferenceRecord, String> {
        let offset = *self
            .offsets
            .get(index)
            .ok_or_else(|| format!("DPO record index {index} out of range"))?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|error| format!("could not seek DPO JSONL: {error}"))?;
        let mut line = String::new();
        let mut reader = BufReader::new(&mut self.file);
        let bytes = reader
            .read_line(&mut line)
            .map_err(|error| format!("could not read DPO record: {error}"))?;
        if bytes == 0 {
            return Err(format!("DPO record index {index} points past EOF"));
        }
        let record: PreferenceRecord = serde_json::from_str(line.trim())
            .map_err(|error| format!("invalid DPO record at index {index}: {error}"))?;
        record.validate(index + 1)?;
        Ok(record)
    }
}

fn input_tensor(example: &EncodedExample, device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(
        TensorData::new(example.input_ids.clone(), [1, example.input_ids.len()]),
        device,
    )
}

fn label_tensor(example: &EncodedExample, device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(
        TensorData::new(example.labels.clone(), [1, example.labels.len()]),
        device,
    )
}

fn scalar_f32(tensor: Tensor<1>) -> Result<f32, String> {
    tensor
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|_| "DPO scalar is not FP32".to_owned())?
        .first()
        .copied()
        .ok_or_else(|| "DPO scalar readback returned no value".to_owned())
}

fn save_dpo_checkpoint(
    output_dir: &Path,
    step: usize,
    adapter: &LoraAdapter,
    optimizer: &ModuleOptimizer,
    metadata: &AdapterMetadata,
    training: AdapterTrainingState,
) -> AdapterResult<(PathBuf, AdapterMetadata)> {
    let directory = output_dir.join("dpo").join(format!("dpo-{step:06}"));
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
    retain_latest_checkpoints(output_dir.join("dpo"), "dpo-", DPO_CHECKPOINT_RETENTION)?;
    Ok((directory, saved_metadata))
}

fn save_best_dpo_checkpoint(
    output_dir: &Path,
    step: usize,
    adapter: &LoraAdapter,
    optimizer: &ModuleOptimizer,
    metadata: &AdapterMetadata,
    training: AdapterTrainingState,
) -> AdapterResult<PathBuf> {
    let directory = output_dir.join("best").join(format!("dpo-{step:06}"));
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
    retain_latest_checkpoints(output_dir.join("best"), "dpo-", 1)?;
    Ok(directory)
}

struct DpoEvaluation {
    loss: f64,
    accuracy: f64,
    pairs: usize,
    batches: usize,
    full_split: bool,
    duration_seconds: f64,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_dpo(
    base_model: &LowRankTransformer,
    policy_adapter: &LoraAdapter,
    reference_adapter: Option<&LoraAdapter>,
    dataset: &PreferenceDataset,
    tokenizer: &Tokenizer,
    dpo_beta: f32,
    max_seq_len: usize,
    vocab_size: usize,
    batch_size: usize,
    validation_batches: usize,
    device: &Device,
) -> Result<DpoEvaluation, String> {
    let started = Instant::now();
    let inference_model = base_model.valid();
    let policy = policy_adapter.valid();
    let mut reader = dataset.open_reader()?;
    let batch_size = batch_size.max(1);
    let full_split = validation_batches == 0;
    let mut order: Vec<usize> = (0..dataset.len()).collect();
    if !full_split {
        order.truncate(
            validation_batches
                .saturating_mul(batch_size)
                .min(dataset.len()),
        );
    }
    if order.is_empty() {
        return Err("validation dataset contains no preference pairs".into());
    }
    let total_batches = order.len().div_ceil(batch_size);
    let mut loss_sum = 0.0f64;
    let mut correct = 0usize;
    let mut pairs = 0usize;
    for chunk in order.chunks(batch_size) {
        for index in chunk {
            let record = reader.read(*index)?;
            let (chosen, rejected) = encode_preference(
                &record,
                tokenizer,
                max_seq_len,
                vocab_size,
                BOS_ID,
                EOS_ID,
            )?;
            let chosen_input = input_tensor(&chosen, device);
            let chosen_labels = label_tensor(&chosen, device);
            let rejected_input = input_tensor(&rejected, device);
            let rejected_labels = label_tensor(&rejected, device);
            let ref_chosen_logits = inference_model
                .forward_with_adapter(chosen_input.clone(), reference_adapter)
                .map_err(|error| error.to_string())?;
            let ref_rejected_logits = inference_model
                .forward_with_adapter(rejected_input.clone(), reference_adapter)
                .map_err(|error| error.to_string())?;
            let ref_chosen_logp =
                masked_response_logprob(ref_chosen_logits, chosen_labels.clone())?;
            let ref_rejected_logp =
                masked_response_logprob(ref_rejected_logits, rejected_labels.clone())?;
            let policy_chosen_logits = inference_model
                .forward_with_adapter(chosen_input, Some(&policy))
                .map_err(|error| error.to_string())?;
            let policy_rejected_logits = inference_model
                .forward_with_adapter(rejected_input, Some(&policy))
                .map_err(|error| error.to_string())?;
            let policy_chosen_logp =
                masked_response_logprob(policy_chosen_logits, chosen_labels)?;
            let policy_rejected_logp =
                masked_response_logprob(policy_rejected_logits, rejected_labels)?;
            let loss = dpo_loss(
                policy_chosen_logp.clone(),
                policy_rejected_logp.clone(),
                ref_chosen_logp,
                ref_rejected_logp,
                dpo_beta,
            )?;
            let loss_value = scalar_f32(loss)?;
            if !loss_value.is_finite() {
                return Err("validation DPO loss is non-finite".into());
            }
            let policy_chosen = scalar_f32(policy_chosen_logp)?;
            let policy_rejected = scalar_f32(policy_rejected_logp)?;
            loss_sum += loss_value as f64;
            if policy_chosen > policy_rejected {
                correct += 1;
            }
            pairs += 1;
        }
    }
    Ok(DpoEvaluation {
        loss: loss_sum / pairs.max(1) as f64,
        accuracy: correct as f64 / pairs.max(1) as f64,
        pairs,
        batches: total_batches,
        full_split,
        duration_seconds: started.elapsed().as_secs_f64(),
    })
}

struct StepMetrics {
    loss: f64,
    policy_chosen: f64,
    policy_rejected: f64,
    reward_chosen: f64,
    reward_rejected: f64,
    accuracy: f64,
}

fn restore_best_dpo_checkpoint(output_dir: &Path) -> Option<((usize, f64), String)> {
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
    let directory = output_dir.join("best").join(format!("dpo-{step:06}"));
    if directory.join("adapter.json").is_file() && directory.join("optimizer.bpk").is_file() {
        Some(((step, loss), directory.display().to_string()))
    } else {
        None
    }
}

pub fn train_dpo(options: DpoOptions) -> AdapterResult<DpoSummary> {
    if options.epochs == 0 && options.max_steps == 0 {
        return Err("either epochs or max_steps must be positive".into());
    }
    if options.validation_interval == 0 {
        return Err("validation_interval must be positive".into());
    }
    if options.early_stop_patience > 0 && options.validation_data.is_none() {
        return Err("early_stop_patience requires validation_data".into());
    }
    if options.batch_size == 0 {
        return Err("batch_size must be positive".into());
    }
    if options.save_every == 0 || options.log_every == 0 {
        return Err("save_every and log_every must be positive".into());
    }
    if !options.learning_rate.is_finite() || options.learning_rate <= 0.0 {
        return Err("learning_rate must be finite and positive".into());
    }
    if !options.weight_decay.is_finite() || options.weight_decay < 0.0 {
        return Err("weight_decay must be finite and nonnegative".into());
    }
    if !options.beta_2.is_finite() || !(0.0..1.0).contains(&options.beta_2) {
        return Err("beta_2 must be in [0, 1)".into());
    }
    if !options.grad_clip.is_finite() || options.grad_clip <= 0.0 {
        return Err("grad_clip must be finite and positive".into());
    }
    if !options.dpo_beta.is_finite() || options.dpo_beta <= 0.0 {
        return Err("dpo_beta must be finite and positive".into());
    }
    options.lora.validate()?;

    let device = Device::cuda(0).autodiff().gradient_checkpointing();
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
    let lora_config = options.lora.clone();
    lora_config.validate_for_model(&model_config)?;
    // Frozen reference/base model: no adapter and no requires-grad params.
    let base_model = base_checkpoint.model.valid();
    drop(base_checkpoint);

    let (tokenizer, tokenizer_sha256) = load_sft_tokenizer(&options.tokenizer, &base_run)?;
    let dataset = PreferenceDataset::index(&options.data)?;
    if dataset.len() < options.batch_size {
        return Err(format!(
            "DPO dataset has {} records, fewer than batch_size {}",
            dataset.len(),
            options.batch_size
        )
        .into());
    }
    let validation_dataset = match options.validation_data.as_deref() {
        Some(path) => Some(PreferenceDataset::index(path)?),
        None => None,
    };
    // Include the final partial batch so every preference pair is trained each epoch.
    let batches_per_epoch = dataset.len().div_ceil(options.batch_size);
    if batches_per_epoch == 0 {
        return Err("DPO dataset contains no records".into());
    }
    let total_steps = if options.epochs > 0 {
        options
            .epochs
            .checked_mul(batches_per_epoch)
            .ok_or("epoch step budget overflowed")?
    } else {
        options.max_steps
    };

    fs::create_dir_all(&options.output)?;
    let run_config_path = options.output.join("dpo_run.json");
    let existing_config: Option<DpoRunConfig> = if options.resume.is_some() {
        Some(serde_json::from_slice(&fs::read(&run_config_path)?)?)
    } else {
        None
    };

    // Resolve the optional initial adapter. On resume the adapter recorded in
    // dpo_run.json is reused so the frozen reference is reconstructed exactly.
    let init_adapter_path = if let Some(existing) = existing_config.as_ref() {
        match (&options.init_adapter, &existing.init_adapter) {
            (Some(path), Some(saved)) => {
                let requested = path.display().to_string();
                if &requested != saved {
                    return Err(format!(
                        "resume DPO run used --init-adapter {saved}, got {requested}"
                    )
                    .into());
                }
                Some(path.clone())
            }
            (Some(_), None) => {
                return Err(
                    "resume DPO run was started without --init-adapter; remove it to resume"
                        .into(),
                )
            }
            (None, Some(saved)) => Some(PathBuf::from(saved)),
            (None, None) => None,
        }
    } else {
        options.init_adapter.clone()
    };

    let mut reference_adapter: Option<LoraAdapter> = None;
    let mut initial_policy_adapter: Option<LoraAdapter> = None;
    let mut init_adapter_weights_sha256: Option<String> = None;
    if let Some(init_dir) = init_adapter_path.as_deref() {
        let (loaded, loaded_metadata) =
            load_lora_adapter(init_dir, Some(&model_config), &device)?;
        loaded_metadata.validate_base_identity(&base_model_sha256, Some(&tokenizer_sha256))?;
        if loaded_metadata.lora != lora_config {
            return Err(format!(
                "initial adapter {} uses a different LoRA config than --lora-* options",
                init_dir.display()
            )
            .into());
        }
        if let Some(existing) = existing_config.as_ref() {
            if let Some(saved_sha) = existing.init_adapter_weights_sha256.as_deref() {
                if saved_sha != loaded_metadata.weights_sha256 {
                    return Err(format!(
                        "initial adapter weights in {} changed since this DPO run started",
                        init_dir.display()
                    )
                    .into());
                }
            }
        }
        init_adapter_weights_sha256 = Some(loaded_metadata.weights_sha256);
        reference_adapter = Some(loaded.clone().valid());
        initial_policy_adapter = Some(loaded);
    }

    let run_config = DpoRunConfig {
        format_version: DPO_RUN_FORMAT_VERSION,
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
        max_seq_len,
        max_steps: total_steps,
        learning_rate: options.learning_rate,
        weight_decay: options.weight_decay,
        beta_2: options.beta_2,
        grad_clip: options.grad_clip,
        save_every: options.save_every,
        log_every: options.log_every,
        dpo_beta: options.dpo_beta,
        lora: lora_config.clone(),
        model_config: ModelConfigRecord::from_config(&model_config),
        init_adapter: init_adapter_path
            .as_ref()
            .map(|path| path.display().to_string()),
        init_adapter_weights_sha256: init_adapter_weights_sha256.clone(),
    };

    if let Some(resume_dir) = options.resume.as_deref() {
        let existing = existing_config.as_ref().expect("resume config loaded");
        if !existing.compatible_for_resume(&run_config) {
            return Err(format!(
                "resume run config in {} does not match current DPO options",
                run_config_path.display()
            )
            .into());
        }
        fs::write(&run_config_path, serde_json::to_vec_pretty(&run_config)?)?;
        if !resume_dir.join("adapter.json").is_file() || !resume_dir.join("optimizer.bpk").is_file()
        {
            return Err(format!(
                "resume DPO directory {} must contain adapter.json, adapter.bin, and optimizer.bpk",
                resume_dir.display()
            )
            .into());
        }
    } else {
        if run_config_path.exists() {
            return Err(format!(
                "output {} already contains dpo_run.json; pass --resume to continue",
                options.output.display()
            )
            .into());
        }
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&run_config_path)?;
        serde_json::to_writer_pretty(std::io::BufWriter::new(file), &run_config)?;
    }

    let (mut adapter, mut metadata, mut completed_steps, mut epoch, mut position, mut optimizer) =
        if let Some(resume_dir) = options.resume.as_deref() {
            let (loaded, loaded_metadata) =
                load_lora_adapter(resume_dir, Some(&model_config), &device)?;
            loaded_metadata.validate_base_identity(&base_model_sha256, Some(&tokenizer_sha256))?;
            let training = loaded_metadata
                .training
                .clone()
                .ok_or("resume DPO checkpoint has no training state")?;
            if training.parameter_ids.is_empty() {
                return Err("resume DPO checkpoint has no parameter IDs".into());
            }
            let adapter = restore_parameter_ids(loaded, &training.parameter_ids)?.train();
            let optimizer = ModuleOptimizer::from(
                AdamWConfig::new()
                    .with_beta_2(options.beta_2)
                    .with_weight_decay(options.weight_decay)
                    .build(),
            )
            .load(resume_dir.join("optimizer.bpk"))
            .map_err(|error| format!("could not load DPO optimizer state: {error}"))?;
            (
                adapter,
                loaded_metadata,
                training.completed_steps,
                training.next_epoch,
                training.next_position,
                optimizer,
            )
        } else {
            let adapter = match initial_policy_adapter {
                Some(initial) => initial.train(),
                None => LoraAdapter::new(lora_config.clone(), model_config.clone(), &device)?.train(),
            };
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

    if completed_steps >= total_steps {
        return Err("resume DPO checkpoint already reached the step budget".into());
    }
    if position >= batches_per_epoch {
        return Err("resume batch position is outside the current DPO dataset epoch".into());
    }

    let mut reader = dataset.open_reader()?;
    let metrics_path = options.output.join("metrics.jsonl");
    let mut current_order = dataset.shuffled_order(options.seed, epoch);
    let mut final_metrics: Option<StepMetrics> = None;
    let mut last_checkpoint = options
        .resume
        .as_ref()
        .map(|path| path.display().to_string())
        .unwrap_or_default();
    let mut last_saved_step = completed_steps;
    let mut best_validation: Option<(usize, f64)> = None;
    let mut last_validation: Option<(f64, f64)> = None;
    let mut best_checkpoint: Option<String> = None;
    if options.resume.is_some() {
        if let Some((validation, checkpoint)) = restore_best_dpo_checkpoint(&options.output) {
            best_validation = Some(validation);
            best_checkpoint = Some(checkpoint);
        }
    }
    let mut validations_without_improvement = 0usize;
    let mut early_stopped = false;
    let started = Instant::now();

    println!(
        "DPO LoRA: base={} init_adapter={} params={} lora_rank={} alpha={} targets={:?} layers={:?} steps={} epochs={} early_stop_patience={} batch={} seq_len={} lr={} beta={} seed={} validation_interval={} validation_batches={} (0=full)",
        checkpoint_dir.display(),
        init_adapter_path
            .as_ref()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "base".to_owned()),
        adapter.parameter_count(),
        lora_config.rank,
        lora_config.alpha,
        lora_config.target_modules,
        lora_config.target_layers,
        total_steps,
        options.epochs,
        options.early_stop_patience,
        options.batch_size,
        max_seq_len,
        options.learning_rate,
        options.dpo_beta,
        options.seed,
        options.validation_interval,
        options.validation_batches,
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
            return Err("DPO batch position is outside the dataset epoch".into());
        }
        let mut metrics = StepMetrics {
            loss: 0.0,
            policy_chosen: 0.0,
            policy_rejected: 0.0,
            reward_chosen: 0.0,
            reward_rejected: 0.0,
            accuracy: 0.0,
        };
        let mut accumulator = GradientsAccumulator::<LoraAdapter>::new();
        let mut valid_targets = 0usize;
        let mut seq_len = 0usize;

        for offset in 0..batch_records {
            let index = current_order[step_base + offset];
            let record = reader.read(index)?;
            let (chosen, rejected) = encode_preference(
                &record,
                &tokenizer,
                max_seq_len,
                model_config.vocab_size,
                BOS_ID,
                EOS_ID,
            )?;
            valid_targets += chosen.valid_targets() + rejected.valid_targets();
            seq_len = seq_len
                .max(chosen.input_ids.len())
                .max(rejected.input_ids.len());
            let weight = 1.0f32 / batch_records as f32;

            let chosen_input = input_tensor(&chosen, &device);
            let chosen_labels = label_tensor(&chosen, &device);
            let rejected_input = input_tensor(&rejected, &device);
            let rejected_labels = label_tensor(&rejected, &device);

            let (loss_tensor, metrics_this) = {
                let reference = reference_adapter.as_ref();
                let ref_chosen_logits =
                    base_model.forward_with_adapter(chosen_input.clone(), reference)?;
                let ref_rejected_logits =
                    base_model.forward_with_adapter(rejected_input.clone(), reference)?;
                let ref_chosen_logp =
                    masked_response_logprob(ref_chosen_logits, chosen_labels.clone())?;
                let ref_rejected_logp =
                    masked_response_logprob(ref_rejected_logits, rejected_labels.clone())?;

                let policy_chosen_logits =
                    base_model.forward_with_adapter(chosen_input, Some(&adapter))?;
                let policy_rejected_logits =
                    base_model.forward_with_adapter(rejected_input, Some(&adapter))?;
                let policy_chosen_logp =
                    masked_response_logprob(policy_chosen_logits, chosen_labels)?;
                let policy_rejected_logp =
                    masked_response_logprob(policy_rejected_logits, rejected_labels)?;

                let loss = dpo_loss(
                    policy_chosen_logp.clone(),
                    policy_rejected_logp.clone(),
                    ref_chosen_logp.clone(),
                    ref_rejected_logp.clone(),
                    options.dpo_beta,
                )?;
                let loss_value = scalar_f32(loss.clone())?;
                if !loss_value.is_finite() {
                    return Err(
                        format!("non-finite DPO loss at step {}", completed_steps + 1).into(),
                    );
                }
                let policy_chosen = scalar_f32(policy_chosen_logp)?;
                let policy_rejected = scalar_f32(policy_rejected_logp)?;
                let ref_chosen = scalar_f32(ref_chosen_logp)?;
                let ref_rejected = scalar_f32(ref_rejected_logp)?;
                let beta = options.dpo_beta as f64;
                let reward_chosen = beta * (policy_chosen as f64 - ref_chosen as f64);
                let reward_rejected = beta * (policy_rejected as f64 - ref_rejected as f64);
                let metrics_this = StepMetrics {
                    loss: loss_value as f64,
                    policy_chosen: policy_chosen as f64,
                    policy_rejected: policy_rejected as f64,
                    reward_chosen,
                    reward_rejected,
                    accuracy: if policy_chosen > policy_rejected {
                        1.0
                    } else {
                        0.0
                    },
                };
                (loss.mul_scalar(weight), metrics_this)
            };

            metrics.loss += metrics_this.loss * weight as f64;
            metrics.policy_chosen += metrics_this.policy_chosen * weight as f64;
            metrics.policy_rejected += metrics_this.policy_rejected * weight as f64;
            metrics.reward_chosen += metrics_this.reward_chosen * weight as f64;
            metrics.reward_rejected += metrics_this.reward_rejected * weight as f64;
            metrics.accuracy += metrics_this.accuracy * weight as f64;

            let grads = loss_tensor.backward();
            let grad_params = GradientsParams::from_grads(grads, &adapter);
            accumulator.accumulate(&adapter, grad_params);
        }

        let mut grad_params = accumulator.grads();
        let (grad_norm_before, grad_norm_after) =
            clip_adapter_gradients(&adapter, &mut grad_params, options.grad_clip)?;
        adapter = optimizer
            .step(options.learning_rate, adapter, grad_params)
            .train();

        completed_steps += 1;
        final_metrics = Some(StepMetrics {
            loss: metrics.loss,
            policy_chosen: metrics.policy_chosen,
            policy_rejected: metrics.policy_rejected,
            reward_chosen: metrics.reward_chosen,
            reward_rejected: metrics.reward_rejected,
            accuracy: metrics.accuracy,
        });
        let duration = step_started.elapsed().as_secs_f64();
        let reward_margin = metrics.reward_chosen - metrics.reward_rejected;
        let end_of_epoch = position + 1 >= batches_per_epoch;
        let mut stop_early = false;
        let validation_due = validation_dataset.is_some()
            && (completed_steps % options.validation_interval == 0
                || end_of_epoch
                || completed_steps == total_steps);
        let mut validation_metrics: Option<(f64, f64)> = None;
        if validation_due {
            if let Some(validation) = validation_dataset.as_ref() {
                let evaluation = evaluate_dpo(
                    &base_model,
                    &adapter,
                    reference_adapter.as_ref(),
                    validation,
                    &tokenizer,
                    options.dpo_beta,
                    max_seq_len,
                    model_config.vocab_size,
                    options.batch_size,
                    options.validation_batches,
                    &device,
                )?;
                last_validation = Some((evaluation.loss, evaluation.accuracy));
                validation_metrics = Some((evaluation.loss, evaluation.accuracy));
                if best_validation
                    .as_ref()
                    .is_none_or(|(_, best)| evaluation.loss < *best)
                {
                    best_validation = Some((completed_steps, evaluation.loss));
                    validations_without_improvement = 0;
                    let next_epoch = if end_of_epoch { epoch + 1 } else { epoch };
                    let next_position = if end_of_epoch { 0 } else { position + 1 };
                    let training = AdapterTrainingState {
                        completed_steps,
                        next_epoch,
                        next_position,
                        parameter_ids: parameter_ids(&adapter),
                        optimizer_sha256: None,
                    };
                    let best_dir = save_best_dpo_checkpoint(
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
                    "step {}/{} dpo validation: loss={:.6} accuracy={:.3} pairs={} batches={} full_split={} {:.2}s",
                    completed_steps,
                    total_steps,
                    evaluation.loss,
                    evaluation.accuracy,
                    evaluation.pairs,
                    evaluation.batches,
                    evaluation.full_split,
                    evaluation.duration_seconds
                );
            }
        }
        let metric = serde_json::json!({
            "step": completed_steps,
            "epoch": epoch,
            "position": position,
            "dpo_loss": metrics.loss,
            "policy_chosen_logp": metrics.policy_chosen,
            "policy_rejected_logp": metrics.policy_rejected,
            "reward_chosen": metrics.reward_chosen,
            "reward_rejected": metrics.reward_rejected,
            "reward_margin": reward_margin,
            "dpo_accuracy": metrics.accuracy,
            "grad_norm_before_clip": grad_norm_before,
            "grad_norm_after_clip": grad_norm_after,
            "learning_rate": options.learning_rate,
            "dpo_beta": options.dpo_beta,
            "valid_targets": valid_targets,
            "seq_len": seq_len,
            "step_seconds": duration,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "validation_loss": validation_metrics.map(|(loss, _)| loss),
            "validation_accuracy": validation_metrics.map(|(_, accuracy)| accuracy),
        });
        write_metrics_line(&metrics_path, &metric)?;
        if completed_steps % options.log_every == 0 || completed_steps == total_steps {
            println!(
                "step {}/{} dpo_loss={:.6} reward_margin={:.4} acc={:.3} grad_norm={:.4} {:.3}s",
                completed_steps,
                total_steps,
                metrics.loss,
                reward_margin,
                metrics.accuracy,
                grad_norm_before,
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
            let (dir, saved_metadata) = save_dpo_checkpoint(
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

    if completed_steps > last_saved_step {
        let training = AdapterTrainingState {
            completed_steps,
            next_epoch: epoch,
            next_position: position,
            parameter_ids: parameter_ids(&adapter),
            optimizer_sha256: None,
        };
        let (dir, _) = save_dpo_checkpoint(
            &options.output,
            completed_steps,
            &adapter,
            &optimizer,
            &metadata,
            training,
        )?;
        last_checkpoint = dir.display().to_string();
    }

    let final_metrics = final_metrics.ok_or("DPO training completed no steps")?;
    Ok(DpoSummary {
        completed_steps,
        final_train_loss: Some(final_metrics.loss),
        final_dpo_accuracy: Some(final_metrics.accuracy),
        final_policy_chosen_logp: Some(final_metrics.policy_chosen),
        final_policy_rejected_logp: Some(final_metrics.policy_rejected),
        final_reward_chosen: Some(final_metrics.reward_chosen),
        final_reward_rejected: Some(final_metrics.reward_rejected),
        final_reward_margin: Some(final_metrics.reward_chosen - final_metrics.reward_rejected),
        validation_loss: last_validation.map(|(loss, _)| loss),
        validation_accuracy: last_validation.map(|(_, accuracy)| accuracy),
        best_validation_loss: best_validation.map(|(_, loss)| loss),
        best_validation_step: best_validation.map(|(step, _)| step),
        dpo_checkpoint: best_checkpoint
            .clone()
            .unwrap_or_else(|| last_checkpoint.clone()),
        best_checkpoint,
        early_stopped,
        init_adapter: run_config.init_adapter.clone(),
        base_model_sha256,
        tokenizer_sha256,
        adapter_parameter_count: adapter.parameter_count(),
        lora_config,
        dpo_beta: options.dpo_beta,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dpo_loss_matches_closed_form_formula() {
        let device = Device::cuda(0);
        let policy_chosen = Tensor::<1>::from_data(TensorData::new(vec![-2.0f32], [1]), &device);
        let policy_rejected = Tensor::<1>::from_data(TensorData::new(vec![-5.0f32], [1]), &device);
        let ref_chosen = Tensor::<1>::from_data(TensorData::new(vec![-3.0f32], [1]), &device);
        let ref_rejected = Tensor::<1>::from_data(TensorData::new(vec![-4.0f32], [1]), &device);
        let beta = 0.1f32;
        let loss = dpo_loss(
            policy_chosen,
            policy_rejected,
            ref_chosen,
            ref_rejected,
            beta,
        )
        .unwrap();
        let loss = scalar_f32(loss).unwrap();
        // margin = beta * (( -2 - -5 ) - ( -3 - -4 )) = 0.1 * (3 - 1) = 0.2
        let expected = (-0.2f64).exp().ln_1p();
        assert!(
            (loss as f64 - expected).abs() < 1e-5,
            "loss={loss} expected={expected}"
        );

        let bad = dpo_loss(
            Tensor::<1>::from_data(TensorData::new(vec![0.0f32], [1]), &device),
            Tensor::<1>::from_data(TensorData::new(vec![0.0f32], [1]), &device),
            Tensor::<1>::from_data(TensorData::new(vec![0.0f32], [1]), &device),
            Tensor::<1>::from_data(TensorData::new(vec![0.0f32], [1]), &device),
            0.0,
        );
        assert!(bad.is_err());
    }

    #[test]
    fn masked_response_logprob_sums_only_response_targets() {
        let device = Device::cuda(0);
        // Positions 0,1,2; labels[:,1..] = [IGNORE, 1], so only logits[0]
        // predicting token 1 contributes. logits[0] favors token 1.
        let logits = Tensor::<3>::from_data(
            TensorData::new(
                vec![0.0f32, 5.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [1, 3, 3],
            ),
            &device,
        );
        let labels =
            Tensor::<2, Int>::from_data(TensorData::new(vec![-100i32, -100, 1], [1, 3]), &device);
        let logp = scalar_f32(masked_response_logprob(logits, labels).unwrap()).unwrap();
        // Softmax over logits [5, 0, 0]: p(token 1) = 1 / (e^5 + 2).
        let expected = -(5.0f32.exp() + 2.0).ln();
        assert!(
            (logp - expected).abs() < 1e-5,
            "logp={logp} expected={expected}"
        );
    }
}
