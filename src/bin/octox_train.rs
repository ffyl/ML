use std::{
    error::Error,
    fs::{self, OpenOptions},
    io::{BufWriter, IsTerminal, Write},
    path::{Path, PathBuf},
    process::Command,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param, ParamGroup, ParamId},
    optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
    tensor::{Gradients, Int},
};
use octox::{
    data::wiki::{DatasetSplit, PAD_ID, SPLIT_SEED, VOCAB_SIZE, load_dataset, load_manifest},
    models::transformer::{OctonionTransformer, OctonionTransformerConfig},
    training::TokenWeightedLoss,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const BATCH_SIZE: usize = 8;
const MAX_BATCH_SIZE: usize = 64;
const D_MODEL: usize = 2048;
const HEADS: usize = 32;
const D_FF: usize = 8192;
const LAYERS: usize = 4;
const DEFAULT_UPDATES: usize = 500;
const MAX_UPDATES: usize = 5_000;
const MAX_EPOCHS: usize = 100;
const SEQUENCE_LENGTH: usize = 128;
const VALIDATION_BATCH_SIZE: usize = 8;
const VALIDATION_SAMPLE_SEED: u64 = SPLIT_SEED ^ 0x6f63_746f_785f_7661;
const DEFAULT_VALIDATION_INTERVAL: usize = 250;
const DEFAULT_VALIDATION_BATCHES: usize = 32;
const PARAMETER_FINITE_CHECK_INTERVAL: usize = 100;
const DEFAULT_LEARNING_RATE: f64 = 0.003;
const DEFAULT_WARMUP_STEPS: usize = 100;
const DEFAULT_MIN_LR_RATIO: f64 = 0.1;
const DEFAULT_GRAD_CLIP: f32 = 1.0;
const DEFAULT_BETA_2: f32 = 0.95;
const DEFAULT_WEIGHT_DECAY: f64 = 0.1;
const DEFAULT_SEED: u64 = 0x6c_2026_12_19;

type AppResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Debug)]
struct Options {
    data_dir: PathBuf,
    output_dir: PathBuf,
    stage: String,
    resume_from: Option<PathBuf>,
    updates: usize,
    epochs: Option<usize>,
    validation_batches: usize,
    validation_interval: usize,
    batch_size: usize,
    allow_resume_smoke_update: bool,
    learning_rate: f64,
    warmup_steps: usize,
    min_lr_ratio: f64,
    grad_clip: f32,
    beta_2: f32,
    weight_decay: f64,
    exclude_weight_decay: bool,
    allow_resume_lr_change: bool,
    seed: u64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct RunConfig {
    stage: String,
    #[serde(default)]
    run_id: String,
    #[serde(default)]
    start_timestamp_utc: String,
    created_unix_seconds: u64,
    source_sha256: String,
    train_artifact_sha256: String,
    validation_artifact_sha256: String,
    manifest_sha256: String,
    tokenizer_sha256: String,
    split_seed: u64,
    epoch_shuffle: String,
    seed: u64,
    vocab_size: usize,
    d_model: usize,
    heads: usize,
    d_ff: usize,
    layers: usize,
    sequence_length: usize,
    batch_size: usize,
    max_updates: usize,
    optimizer: String,
    learning_rate: f64,
    #[serde(default)]
    warmup_steps: usize,
    #[serde(default = "default_min_lr_ratio")]
    min_lr_ratio: f64,
    learning_rate_is_experimental_candidate: bool,
    weight_decay: f64,
    weight_decay_is_experimental_candidate: bool,
    validation_interval_updates: usize,
    validation_batches: String,
    pad_token_id: u32,
    device: String,
    initialization: String,
    resumed_from: Option<String>,
    #[serde(default)]
    precision: String,
    #[serde(default)]
    architecture: String,
    #[serde(default = "default_octonion_forward_kernel")]
    octonion_forward_kernel: String,
    #[serde(default = "default_octonion_forward_kernel")]
    octonion_dw_kernel: String,
    #[serde(default)]
    adamw_beta_1: f32,
    #[serde(default = "default_beta_2")]
    adamw_beta_2: f32,
    #[serde(default)]
    adamw_epsilon: f32,
    #[serde(default)]
    adamw_amsgrad: bool,
    #[serde(default)]
    adamw_cautious_weight_decay: bool,
    #[serde(default)]
    gradient_clipping: Option<String>,
    #[serde(default)]
    exclude_weight_decay_from_embeddings_norms_and_lm_head: bool,
    #[serde(default)]
    cuda_rng_seed_source: String,
    #[serde(default)]
    validation_sample_seed: u64,
    #[serde(default)]
    validation_sample_windows: usize,
    #[serde(default)]
    validation_sample_targets: u64,
    #[serde(default)]
    validation_sample_sha256: String,
    #[serde(default)]
    validation_unigram_entropy_nats: f64,
    #[serde(default)]
    git_commit: Option<String>,
    #[serde(default)]
    rustc_version: Option<String>,
    #[serde(default)]
    cuda_toolkit_version: Option<String>,
    #[serde(default)]
    cuda_driver_version: Option<String>,
    #[serde(default)]
    cuda_device_name: Option<String>,
    #[serde(default)]
    cudarc_cuda_version_override: Option<String>,
    #[serde(default)]
    burn_version: String,
    #[serde(default)]
    cubecl_version: String,
    #[serde(default)]
    cubecl_cuda_version: String,
    #[serde(default)]
    safety_stop_policy: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct DatasetIdentity {
    source_sha256: String,
    train_artifact_sha256: String,
    validation_artifact_sha256: String,
    manifest_sha256: String,
    tokenizer_sha256: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct SamplerPosition {
    next_epoch: u64,
    next_batch_index: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct CheckpointMetadata {
    format_version: u32,
    completed_updates: usize,
    sampler_position: SamplerPosition,
    run_config: RunConfig,
    dataset: DatasetIdentity,
    parameter_ids: Vec<u64>,
    runtime_rng_state: String,
    #[serde(default)]
    checkpoint_identity: String,
    #[serde(default)]
    model_sha256: String,
    #[serde(default)]
    optimizer_sha256: String,
}

struct ParameterIdCollector {
    ids: Vec<u64>,
}

impl ModuleVisitor for ParameterIdCollector {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.ids.push(param.id.val());
    }
}

struct ParameterIdRestorer<'a> {
    ids: &'a [u64],
    next: usize,
    incomplete: bool,
}

impl ModuleMapper for ParameterIdRestorer<'_> {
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

#[derive(Serialize)]
struct MetricRow {
    run_id: String,
    checkpoint_identity: String,
    checkpoint_persisted: bool,
    step: usize,
    epoch: u64,
    train_loss: Option<f64>,
    validation_loss: Option<f64>,
    validation_perplexity: Option<f64>,
    validation_targets: Option<u64>,
    validation_duration_seconds: Option<f64>,
    gradient_norm: Option<f64>,
    gradient_norm_before_clip: Option<f64>,
    gradient_norm_after_clip: Option<f64>,
    effective_learning_rate: Option<f64>,
    forward_seconds: Option<f64>,
    loss_seconds: Option<f64>,
    backward_seconds: Option<f64>,
    grad_norm_seconds: Option<f64>,
    optimizer_seconds: Option<f64>,
    non_pad_targets_processed: u64,
    cumulative_non_pad_targets_processed: u64,
    targets_per_second: Option<f64>,
    step_duration_seconds: Option<f64>,
    elapsed_seconds: f64,
    cuda_process_memory_mib: Option<u64>,
    cuda_device_memory_used_mib: Option<u64>,
    cuda_device_memory_free_mib: Option<u64>,
    cuda_memory_observation_error: Option<String>,
    status: &'static str,
}

#[derive(Clone, Debug, Serialize)]
struct ValidationRecord {
    step: usize,
    loss: f64,
    perplexity: f64,
    valid_targets: u64,
    batches: usize,
    full_split: bool,
    duration_seconds: f64,
}

struct Evaluation {
    loss: f64,
    valid_targets: u64,
    batches: usize,
    full_split: bool,
    duration_seconds: f64,
}

struct ActiveRun {
    output_dir: PathBuf,
    run_id: String,
    last_successful_step: usize,
    latest_checkpoint_step: Option<usize>,
}

#[derive(Debug, Serialize)]
struct CheckpointInventoryItem {
    step: usize,
    checkpoint_identity: String,
    model_sha256: String,
    optimizer_sha256: String,
    model_size_bytes: u64,
    optimizer_size_bytes: u64,
}

#[derive(Default)]
struct ParameterFiniteVisitor {
    all_finite: Option<Tensor<1, burn::tensor::Bool>>,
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

#[derive(Default)]
struct MemorySnapshot {
    process_memory_mib: Option<u64>,
    device_used_mib: Option<u64>,
    device_free_mib: Option<u64>,
    error: Option<String>,
}

struct RuntimeVersions {
    git_commit: Option<String>,
    rustc: Option<String>,
    cuda_toolkit: Option<String>,
    cuda_driver: Option<String>,
    cuda_device: Option<String>,
    cudarc_override: Option<String>,
}

struct GradientNormVisitor<'a> {
    gradients: &'a Gradients,
    squared_norm: Option<Tensor<1>>,
    missing: usize,
}

impl ModuleVisitor for GradientNormVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Some(gradient) = param.val().grad(self.gradients) else {
            self.missing += 1;
            return;
        };
        let squared_norm = gradient.square().sum();
        self.squared_norm = Some(match self.squared_norm.take() {
            Some(total) => total + squared_norm,
            None => squared_norm,
        });
    }
}

struct GradientScaleVisitor<'a> {
    gradients: &'a mut Gradients,
    scale: f32,
}

impl ModuleVisitor for GradientScaleVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(gradient) = param.val().grad(self.gradients) {
            param
                .val()
                .grad_replace(self.gradients, gradient.mul_scalar(self.scale));
        }
    }
}

fn clip_global_gradient_norm<M: Module>(
    model: &M,
    gradients: &mut Gradients,
    max_norm: f32,
) -> AppResult<(f32, f32)> {
    let norm_before = gradient_norm(model, gradients)?;
    if norm_before > max_norm {
        let scale = max_norm / norm_before;
        model.visit(&mut GradientScaleVisitor { gradients, scale });
        Ok((norm_before, max_norm))
    } else {
        Ok((norm_before, norm_before))
    }
}

fn effective_learning_rate(
    peak_lr: f64,
    warmup_steps: usize,
    total_steps: usize,
    step: usize,
    min_lr_ratio: f64,
) -> f64 {
    if warmup_steps > 0 && step <= warmup_steps {
        return peak_lr * step as f64 / warmup_steps as f64;
    }
    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    let decay_step = step.saturating_sub(warmup_steps).min(decay_steps);
    let progress = decay_step as f64 / decay_steps as f64;
    let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
    peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
}

fn default_min_lr_ratio() -> f64 {
    DEFAULT_MIN_LR_RATIO
}

fn default_beta_2() -> f32 {
    DEFAULT_BETA_2
}

fn build_optimizer(options: &Options) -> ModuleOptimizer {
    let decay = AdamWConfig::new()
        .with_beta_2(options.beta_2)
        .with_weight_decay(options.weight_decay as f32)
        .build();
    let mut optimizer = ModuleOptimizer::from(decay);
    if options.exclude_weight_decay {
        let no_decay = AdamWConfig::new()
            .with_beta_2(options.beta_2)
            .with_weight_decay(0.0)
            .build();
        optimizer = optimizer.with_group(
            ParamGroup::from_any_predicates(vec![
                "token_embedding",
                "position_embedding",
                "norm",
                "lm_head",
            ]),
            no_decay,
            None,
        );
    }
    optimizer
}

fn usage() -> &'static str {
    "usage: octox_train [--data-dir PATH] [--output-dir PATH] \
     [--stage LABEL] \
     [--resume-from CHECKPOINT_DIR] [--updates 1..=5000 | --epochs 1..=100] \
     [--validation-interval POSITIVE_INTEGER] [--validation-batches N (0=full)] \
     [--batch-size 1..=64] [--lr VALUE] [--warmup-steps N] [--min-lr-ratio 0..=1] \
     [--grad-clip VALUE] [--beta2 VALUE] [--weight-decay VALUE] [--seed U64] \
     [--no-weight-decay-exclusions] [--allow-resume-lr-change] [--allow-resume-smoke-update]"
}

fn parse_options() -> AppResult<Options> {
    let mut options = Options {
        data_dir: PathBuf::from("data/processed/wiki_en"),
        output_dir: PathBuf::from("target/octox_train_run"),
        stage: "OctoX Stage 8B controlled language-model training".to_owned(),
        resume_from: None,
        updates: DEFAULT_UPDATES,
        epochs: None,
        validation_batches: DEFAULT_VALIDATION_BATCHES,
        validation_interval: DEFAULT_VALIDATION_INTERVAL,
        batch_size: BATCH_SIZE,
        allow_resume_smoke_update: false,
        learning_rate: DEFAULT_LEARNING_RATE,
        warmup_steps: DEFAULT_WARMUP_STEPS,
        min_lr_ratio: DEFAULT_MIN_LR_RATIO,
        grad_clip: DEFAULT_GRAD_CLIP,
        beta_2: DEFAULT_BETA_2,
        weight_decay: DEFAULT_WEIGHT_DECAY,
        exclude_weight_decay: true,
        allow_resume_lr_change: false,
        seed: DEFAULT_SEED,
    };
    let mut updates_were_set = false;
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == "--allow-resume-smoke-update" {
            options.allow_resume_smoke_update = true;
            continue;
        }
        if argument == "--allow-resume-lr-change" {
            options.allow_resume_lr_change = true;
            continue;
        }
        if argument == "--no-weight-decay-exclusions" {
            options.exclude_weight_decay = false;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {argument}\n{}", usage()))?;
        match argument.as_str() {
            "--data-dir" => options.data_dir = PathBuf::from(value),
            "--output-dir" => options.output_dir = PathBuf::from(value),
            "--stage" => options.stage = value,
            "--resume-from" => options.resume_from = Some(PathBuf::from(value)),
            "--updates" => {
                updates_were_set = true;
                options.updates = value.parse()?;
            }
            "--epochs" => options.epochs = Some(value.parse()?),
            "--validation-interval" => options.validation_interval = value.parse()?,
            "--validation-batches" => options.validation_batches = value.parse()?,
            "--batch-size" => options.batch_size = value.parse()?,
            "--lr" => options.learning_rate = value.parse()?,
            "--warmup-steps" => options.warmup_steps = value.parse()?,
            "--min-lr-ratio" => options.min_lr_ratio = value.parse()?,
            "--grad-clip" => options.grad_clip = value.parse()?,
            "--beta2" => options.beta_2 = value.parse()?,
            "--weight-decay" => options.weight_decay = value.parse()?,
            "--seed" => options.seed = value.parse()?,
            _ => return Err(format!("unknown option: {argument}\n{}", usage()).into()),
        }
    }
    if updates_were_set && options.epochs.is_some() {
        return Err("choose either --updates or --epochs, not both".into());
    }
    if options
        .epochs
        .is_some_and(|epochs| epochs == 0 || epochs > MAX_EPOCHS)
    {
        return Err(format!("epochs must be in 1..={MAX_EPOCHS}").into());
    }
    let is_resume_smoke_step = options.allow_resume_smoke_update
        && options.resume_from.is_some()
        && options.updates == MAX_UPDATES + 1;
    if options.epochs.is_none()
        && (options.updates == 0 || (options.updates > MAX_UPDATES && !is_resume_smoke_step))
    {
        return Err(format!("updates must be in 1..={MAX_UPDATES}").into());
    }
    if options.validation_interval == 0 {
        return Err("validation interval must be positive".into());
    }
    if options.batch_size == 0 || options.batch_size > MAX_BATCH_SIZE {
        return Err(format!("batch size must be in 1..={MAX_BATCH_SIZE}").into());
    }
    if !options.learning_rate.is_finite() || options.learning_rate <= 0.0 {
        return Err("learning rate must be finite and positive".into());
    }
    if !options.min_lr_ratio.is_finite() || !(0.0..=1.0).contains(&options.min_lr_ratio) {
        return Err("minimum LR ratio must be finite and in 0..=1".into());
    }
    if !options.grad_clip.is_finite() || options.grad_clip <= 0.0 {
        return Err("gradient clipping norm must be finite and positive".into());
    }
    if !options.beta_2.is_finite() || !(0.0..1.0).contains(&options.beta_2) {
        return Err("AdamW beta2 must be finite and in 0..1".into());
    }
    if !options.weight_decay.is_finite() || options.weight_decay < 0.0 {
        return Err("weight decay must be finite and nonnegative".into());
    }
    Ok(options)
}

fn dataset_identity(
    data_dir: &Path,
    manifest: &octox::data::wiki::DatasetManifest,
) -> AppResult<DatasetIdentity> {
    let manifest_sha256 = fs::read_to_string(data_dir.join("manifest.sha256"))?
        .trim()
        .to_owned();
    if manifest_sha256.len() != 64 || !manifest_sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err("dataset manifest.sha256 is not a valid SHA-256 digest".into());
    }
    Ok(DatasetIdentity {
        source_sha256: manifest.source_sha256.clone(),
        train_artifact_sha256: manifest.train.artifact_sha256.clone(),
        validation_artifact_sha256: manifest.validation.artifact_sha256.clone(),
        manifest_sha256,
        tokenizer_sha256: manifest.tokenizer_sha256.clone(),
    })
}

fn create_output_dir(path: &Path) -> AppResult<PathBuf> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .ok_or("output directory must have a final path component")?
        .to_string_lossy();
    fs::create_dir_all(parent)?;
    for suffix in 0_u64.. {
        let candidate = if suffix == 0 {
            path.to_path_buf()
        } else {
            parent.join(format!("{name}_{suffix:03}"))
        };
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
    unreachable!("the u64 suffix range is finite")
}

fn write_run_config(path: &Path, config: &RunConfig) -> AppResult<()> {
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, config)?;
    writer.flush()?;
    Ok(())
}

fn default_octonion_forward_kernel() -> String {
    "dense_fp16".to_owned()
}

fn show_training_progress(
    step: usize,
    total_steps: usize,
    batches_per_epoch: usize,
    loss: f32,
    targets_per_second: f64,
    elapsed: f64,
    end_line: bool,
) {
    let stdout = std::io::stdout();
    if !stdout.is_terminal() {
        return;
    }
    let width = 24usize;
    let fraction = step as f64 / total_steps.max(1) as f64;
    let filled = (fraction * width as f64).round() as usize;
    let bar = format!(
        "{}{}",
        "█".repeat(filled.min(width)),
        "░".repeat(width - filled.min(width))
    );
    let average_step_seconds = elapsed / step.max(1) as f64;
    let remaining_seconds = average_step_seconds * total_steps.saturating_sub(step) as f64;
    let epoch = step.div_ceil(batches_per_epoch.max(1));
    let epoch_step = (step - 1) % batches_per_epoch.max(1) + 1;
    let line = format!(
        "\r\x1b[2K[{bar}] {:>3.0}% {step}/{total_steps} | эпоха {epoch} {epoch_step}/{} | loss {loss:.4} | {:.1} tok/s | прошло {} осталось {}",
        fraction * 100.0,
        batches_per_epoch,
        targets_per_second,
        format_duration(elapsed),
        format_duration(remaining_seconds),
    );
    let mut output = stdout.lock();
    let _ = output.write_all(line.as_bytes());
    if end_line {
        let _ = output.write_all(b"\n");
    }
    let _ = output.flush();
}

fn format_duration(seconds: f64) -> String {
    let total_seconds = seconds.max(0.0).round() as u64;
    let hours = total_seconds / 3600;
    let minutes = (total_seconds % 3600) / 60;
    let seconds = total_seconds % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{seconds:02}")
    } else {
        format!("{minutes}:{seconds:02}")
    }
}

fn read_float_scalar(tensor: Tensor<1>) -> AppResult<f32> {
    Ok(tensor
        .try_into_data()?
        .try_to_vec::<f32>()?
        .first()
        .copied()
        .ok_or("expected one scalar value")?)
}

fn read_int_scalar(tensor: Tensor<1, Int>) -> AppResult<i32> {
    Ok(tensor
        .try_into_data()?
        .try_to_vec::<i32>()?
        .first()
        .copied()
        .ok_or("expected one integer scalar value")?)
}

fn valid_target_count(tokens: Tensor<2, Int>) -> AppResult<u64> {
    let [batch, sequence_length] = tokens.dims();
    if sequence_length < 2 {
        return Err("token batch must contain at least two positions".into());
    }
    let count = tokens
        .slice([0..batch, 1..sequence_length])
        .not_equal_elem(PAD_ID as i32)
        .int()
        .sum();
    let count = read_int_scalar(count)?;
    u64::try_from(count).map_err(|error| error.into())
}

fn gradient_norm<M: Module>(model: &M, gradients: &Gradients) -> AppResult<f32> {
    let mut visitor = GradientNormVisitor {
        gradients,
        squared_norm: None,
        missing: 0,
    };
    model.visit(&mut visitor);
    if visitor.missing != 0 {
        return Err(format!(
            "{} trainable parameters did not receive gradients",
            visitor.missing
        )
        .into());
    }
    let squared_norm = visitor
        .squared_norm
        .ok_or("model has no floating-point parameters")?;
    Ok(read_float_scalar(squared_norm.sqrt())?)
}

fn command_output(arguments: &[&str]) -> Result<String, String> {
    let output = Command::new("nvidia-smi")
        .args(arguments)
        .output()
        .map_err(|error| format!("nvidia-smi unavailable: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "nvidia-smi {} failed: {}",
            arguments.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    String::from_utf8(output.stdout)
        .map_err(|error| format!("nvidia-smi returned non-UTF-8 output: {error}"))
}

fn optional_command_output(program: &str, arguments: &[&str]) -> Option<String> {
    let output = Command::new(program).args(arguments).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let output = String::from_utf8(output.stdout).ok()?;
    let output = output.trim().to_owned();
    (!output.is_empty()).then_some(output)
}

fn runtime_versions() -> RuntimeVersions {
    let cuda = optional_command_output(
        "nvidia-smi",
        &["--query-gpu=name,driver_version", "--format=csv,noheader"],
    )
    .and_then(|line| {
        let mut fields = line.split(',').map(str::trim);
        Some((fields.next()?.to_owned(), fields.next()?.to_owned()))
    });
    let cuda_toolkit = optional_command_output("nvcc", &["--version"]).and_then(|output| {
        let release = output.split("release ").nth(1)?.split(',').next()?;
        Some(release.to_owned())
    });
    RuntimeVersions {
        git_commit: optional_command_output("git", &["rev-parse", "HEAD"]),
        rustc: optional_command_output("rustc", &["--version"]),
        cuda_toolkit,
        cuda_driver: cuda.as_ref().map(|(_, driver)| driver.clone()),
        cuda_device: cuda.map(|(device, _)| device),
        cudarc_override: std::env::var("CUDARC_CUDA_VERSION").ok(),
    }
}

fn utc_timestamp() -> AppResult<String> {
    let output = Command::new("date")
        .args(["--utc", "+%Y-%m-%dT%H:%M:%SZ"])
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "date failed while recording the run start timestamp: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

fn memory_snapshot() -> MemorySnapshot {
    let mut snapshot = MemorySnapshot::default();
    match command_output(&[
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    ]) {
        Ok(output) => {
            for line in output.lines() {
                let mut fields = line.split(',').map(str::trim);
                let Some(pid) = fields.next().and_then(|value| value.parse::<u32>().ok()) else {
                    continue;
                };
                if pid == std::process::id() {
                    snapshot.process_memory_mib =
                        fields.next().and_then(|value| value.parse::<u64>().ok());
                    break;
                }
            }
            if snapshot.process_memory_mib.is_none() && snapshot.error.is_none() {
                snapshot.error = Some(format!(
                    "nvidia-smi did not report process {}",
                    std::process::id()
                ));
            }
        }
        Err(error) => snapshot.error = Some(error),
    }

    match command_output(&[
        "--query-gpu=memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]) {
        Ok(output) => {
            if let Some(line) = output.lines().next() {
                let mut fields = line.split(',').map(str::trim);
                snapshot.device_used_mib = fields.next().and_then(|value| value.parse().ok());
                snapshot.device_free_mib = fields.next().and_then(|value| value.parse().ok());
            }
        }
        Err(error) => {
            snapshot.error = Some(match snapshot.error.take() {
                Some(previous) => format!("{previous}; {error}"),
                None => error,
            })
        }
    }
    snapshot
}

fn csv_number(value: Option<f64>) -> String {
    value.map_or_else(String::new, |value| format!("{value:.8}"))
}

fn write_csv_row(writer: &mut impl Write, row: &MetricRow) -> AppResult<()> {
    let fields = [
        row.run_id.clone(),
        row.checkpoint_identity.clone(),
        row.checkpoint_persisted.to_string(),
        row.step.to_string(),
        row.epoch.to_string(),
        csv_number(row.train_loss),
        csv_number(row.validation_loss),
        csv_number(row.validation_perplexity),
        row.validation_targets
            .map_or_else(String::new, |v| v.to_string()),
        csv_number(row.validation_duration_seconds),
        csv_number(row.gradient_norm),
        csv_number(row.gradient_norm_before_clip),
        csv_number(row.gradient_norm_after_clip),
        csv_number(row.effective_learning_rate),
        csv_number(row.forward_seconds),
        csv_number(row.loss_seconds),
        csv_number(row.backward_seconds),
        csv_number(row.grad_norm_seconds),
        csv_number(row.optimizer_seconds),
        row.non_pad_targets_processed.to_string(),
        row.cumulative_non_pad_targets_processed.to_string(),
        csv_number(row.targets_per_second),
        csv_number(row.step_duration_seconds),
        format!("{:.8}", row.elapsed_seconds),
        row.cuda_process_memory_mib
            .map_or_else(String::new, |v| v.to_string()),
        row.cuda_device_memory_used_mib
            .map_or_else(String::new, |v| v.to_string()),
        row.cuda_device_memory_free_mib
            .map_or_else(String::new, |v| v.to_string()),
        row.cuda_memory_observation_error
            .as_deref()
            .unwrap_or_default()
            .replace(',', ";")
            .replace('\n', " ")
            .replace('\r', " "),
        row.status.to_owned(),
    ];
    writeln!(writer, "{}", fields.join(","))?;
    Ok(())
}

fn write_metric_row(
    csv: &mut impl Write,
    jsonl: &mut impl Write,
    row: &MetricRow,
) -> AppResult<()> {
    write_csv_row(csv, row)?;
    serde_json::to_writer(&mut *jsonl, row)?;
    writeln!(jsonl)?;
    csv.flush()?;
    jsonl.flush()?;
    Ok(())
}

fn parameter_ids<M: Module>(model: &M) -> Vec<u64> {
    let mut collector = ParameterIdCollector { ids: Vec::new() };
    model.visit(&mut collector);
    collector.ids
}

fn parameters_are_finite<M: Module>(model: &M) -> AppResult<bool> {
    let mut visitor = ParameterFiniteVisitor::default();
    model.visit(&mut visitor);
    if visitor.parameters == 0 {
        return Err("model has no floating-point parameters to validate".into());
    }
    let finite = visitor
        .all_finite
        .ok_or("model parameter finite check produced no result")?;
    Ok(read_int_scalar(finite.int())? != 0)
}

fn sha256_file(path: &Path) -> AppResult<String> {
    let digest = Sha256::digest(fs::read(path)?);
    Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn restore_parameter_ids<M: Module>(model: M, ids: &[u64]) -> AppResult<M> {
    let mut current_ids = parameter_ids(&model);
    if current_ids.len() != ids.len() {
        return Err(format!(
            "checkpoint has {} parameter IDs but model has {} floating parameters",
            ids.len(),
            current_ids.len()
        )
        .into());
    }
    let expected_count = current_ids.len();
    current_ids.clear();
    current_ids.extend_from_slice(ids);
    current_ids.sort_unstable();
    if current_ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("checkpoint contains duplicate parameter IDs".into());
    }
    let mut mapper = ParameterIdRestorer {
        ids,
        next: 0,
        incomplete: false,
    };
    let model = model.map(&mut mapper);
    if mapper.incomplete || mapper.next != expected_count {
        return Err("could not restore all checkpoint parameter IDs".into());
    }
    Ok(model)
}

fn sampler_position(
    completed_updates: usize,
    batches_per_epoch: usize,
) -> AppResult<SamplerPosition> {
    if batches_per_epoch == 0 {
        return Err("training split produced no batches".into());
    }
    Ok(SamplerPosition {
        next_epoch: u64::try_from(completed_updates / batches_per_epoch)?,
        next_batch_index: completed_updates % batches_per_epoch,
    })
}

fn checkpoint(
    output_dir: &Path,
    step: usize,
    model: &OctonionTransformer,
    optimizer: &ModuleOptimizer,
    run_config: &RunConfig,
    dataset: &DatasetIdentity,
    batches_per_epoch: usize,
) -> AppResult<()> {
    let path = output_dir.join(format!("checkpoint-{step:06}"));
    if path.exists() {
        return Err(format!("refusing to overwrite checkpoint: {}", path.display()).into());
    }
    let staging_path = output_dir.join(format!(".checkpoint-{step:06}.tmp-{}", std::process::id()));
    if staging_path.exists() {
        return Err(format!(
            "refusing to overwrite checkpoint staging directory: {}",
            staging_path.display()
        )
        .into());
    }
    fs::create_dir(&staging_path)?;
    model
        .clone()
        .save_file(staging_path.join("model.bpk"))
        .map_err(|error| format!("save model checkpoint at step {step}: {error}"))?;
    optimizer
        .save(staging_path.join("optimizer.bpk"))
        .map_err(|error| format!("save optimizer checkpoint at step {step}: {error}"))?;
    let model_sha256 = sha256_file(&staging_path.join("model.bpk"))?;
    let optimizer_sha256 = sha256_file(&staging_path.join("optimizer.bpk"))?;
    let metadata = CheckpointMetadata {
        format_version: 1,
        completed_updates: step,
        sampler_position: sampler_position(step, batches_per_epoch)?,
        run_config: run_config.clone(),
        dataset: dataset.clone(),
        parameter_ids: parameter_ids(model),
        runtime_rng_state: "No stochastic training operations occur after model initialization; the data sampler is derived from the recorded seed and position. CUDA RNG state is not serialized.".to_owned(),
        checkpoint_identity: format!("{}#step-{step:06}", run_config.run_id),
        model_sha256,
        optimizer_sha256,
    };
    {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(staging_path.join("checkpoint.json"))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, &metadata)?;
        writer.flush()?;
    }
    for filename in ["model.bpk", "optimizer.bpk", "checkpoint.json"] {
        let file = staging_path.join(filename);
        if !file.is_file() || fs::metadata(&file)?.len() == 0 {
            return Err(format!("checkpoint step {step} is missing a non-empty {filename}").into());
        }
    }
    fs::rename(&staging_path, &path)?;
    for filename in ["model.bpk", "optimizer.bpk", "checkpoint.json"] {
        if !path.join(filename).is_file() {
            return Err(format!("checkpoint step {step} was published without {filename}").into());
        }
    }
    Ok(())
}

fn checkpoint_if_missing(
    output_dir: &Path,
    step: usize,
    model: &OctonionTransformer,
    optimizer: &ModuleOptimizer,
    run_config: &RunConfig,
    dataset: &DatasetIdentity,
    batches_per_epoch: usize,
) -> AppResult<()> {
    let path = output_dir.join(format!("checkpoint-{step:06}"));
    if path.exists() {
        let metadata = read_checkpoint_metadata(&path)?;
        if metadata.completed_updates != step {
            return Err(format!("checkpoint metadata step mismatch at {}", path.display()).into());
        }
        return Ok(());
    }
    checkpoint(
        output_dir,
        step,
        model,
        optimizer,
        run_config,
        dataset,
        batches_per_epoch,
    )
}

fn read_checkpoint_metadata(path: &Path) -> AppResult<CheckpointMetadata> {
    let metadata: CheckpointMetadata =
        serde_json::from_slice(&fs::read(path.join("checkpoint.json")).map_err(|error| {
            format!(
                "checkpoint {} has no resumable Stage 7 metadata: {error}",
                path.display()
            )
        })?)?;
    if metadata.format_version != 1 {
        return Err(format!(
            "unsupported checkpoint metadata version {}",
            metadata.format_version
        )
        .into());
    }
    for filename in ["model.bpk", "optimizer.bpk"] {
        let file_path = path.join(filename);
        if !file_path.is_file() || fs::metadata(&file_path)?.len() == 0 {
            return Err(format!(
                "checkpoint is missing a non-empty required file {}",
                file_path.display()
            )
            .into());
        }
    }
    if !metadata.model_sha256.is_empty()
        && metadata.model_sha256 != sha256_file(&path.join("model.bpk"))?
    {
        return Err("checkpoint model SHA-256 does not match its metadata".into());
    }
    if !metadata.optimizer_sha256.is_empty()
        && metadata.optimizer_sha256 != sha256_file(&path.join("optimizer.bpk"))?
    {
        return Err("checkpoint optimizer SHA-256 does not match its metadata".into());
    }
    Ok(metadata)
}

fn checkpoint_inventory(
    output_dir: &Path,
    steps: &[usize],
    dataset: &DatasetIdentity,
    run_id: &str,
    batches_per_epoch: usize,
) -> AppResult<Vec<CheckpointInventoryItem>> {
    let mut inventory = Vec::with_capacity(steps.len());
    for &step in steps {
        let path = output_dir.join(format!("checkpoint-{step:06}"));
        let metadata = read_checkpoint_metadata(&path)?;
        if metadata.completed_updates != step
            || metadata.dataset != *dataset
            || metadata.sampler_position != sampler_position(step, batches_per_epoch)?
            || metadata.checkpoint_identity != format!("{run_id}#step-{step:06}")
        {
            return Err(format!("checkpoint metadata verification failed at step {step}").into());
        }
        let model_path = path.join("model.bpk");
        let optimizer_path = path.join("optimizer.bpk");
        inventory.push(CheckpointInventoryItem {
            step,
            checkpoint_identity: metadata.checkpoint_identity,
            model_sha256: metadata.model_sha256,
            optimizer_sha256: metadata.optimizer_sha256,
            model_size_bytes: fs::metadata(model_path)?.len(),
            optimizer_size_bytes: fs::metadata(optimizer_path)?.len(),
        });
    }
    Ok(inventory)
}

fn validate_resume_config(
    saved: &RunConfig,
    current: &RunConfig,
    allow_lr_change: bool,
) -> AppResult<()> {
    let mut comparable = saved.clone();
    comparable.stage = current.stage.clone();
    comparable.run_id = current.run_id.clone();
    comparable.start_timestamp_utc = current.start_timestamp_utc.clone();
    comparable.created_unix_seconds = current.created_unix_seconds;
    comparable.max_updates = current.max_updates;
    if allow_lr_change {
        comparable.learning_rate = current.learning_rate;
        comparable.warmup_steps = current.warmup_steps;
        comparable.min_lr_ratio = current.min_lr_ratio;
    }
    comparable.validation_interval_updates = current.validation_interval_updates;
    comparable.validation_batches = current.validation_batches.clone();
    comparable.resumed_from = current.resumed_from.clone();
    comparable.precision = current.precision.clone();
    comparable.architecture = current.architecture.clone();
    comparable.adamw_beta_1 = current.adamw_beta_1;
    comparable.adamw_beta_2 = current.adamw_beta_2;
    comparable.adamw_epsilon = current.adamw_epsilon;
    comparable.adamw_amsgrad = current.adamw_amsgrad;
    comparable.adamw_cautious_weight_decay = current.adamw_cautious_weight_decay;
    comparable.gradient_clipping = current.gradient_clipping.clone();
    comparable.safety_stop_policy = current.safety_stop_policy.clone();
    comparable.git_commit = current.git_commit.clone();
    comparable.rustc_version = current.rustc_version.clone();
    comparable.cuda_toolkit_version = current.cuda_toolkit_version.clone();
    comparable.cuda_driver_version = current.cuda_driver_version.clone();
    comparable.cuda_device_name = current.cuda_device_name.clone();
    comparable.cudarc_cuda_version_override = current.cudarc_cuda_version_override.clone();
    comparable.burn_version = current.burn_version.clone();
    comparable.cubecl_version = current.cubecl_version.clone();
    comparable.cubecl_cuda_version = current.cubecl_cuda_version.clone();
    if comparable != *current {
        return Err(
            "resume configuration differs from checkpoint (only total update target may change)"
                .into(),
        );
    }
    Ok(())
}

fn evaluate_batches(
    model: &OctonionTransformer,
    batches: impl IntoIterator<Item = Tensor<2, Int>>,
) -> AppResult<(f64, u64, usize)> {
    let validation_model = model.valid();
    let mut aggregate = TokenWeightedLoss::default();
    let mut batch_count = 0usize;
    for tokens in batches {
        let count = valid_target_count(tokens.clone())?;
        if count == 0 {
            return Err("validation batch contains no non-PAD targets".into());
        }
        let logits = validation_model.forward(tokens.clone())?;
        let loss = validation_model.next_token_loss(logits, tokens)?;
        let loss = read_float_scalar(loss)?;
        aggregate.add_batch_mean(f64::from(loss), count)?;
        batch_count += 1;
    }
    Ok((aggregate.mean()?, aggregate.target_count(), batch_count))
}

fn evaluate(
    model: &OctonionTransformer,
    validation: &octox::data::wiki::TokenizedDataset,
    device: &Device,
    max_batches: usize,
) -> AppResult<Evaluation> {
    let started = Instant::now();
    let (batches, full_split) = if max_batches == 0 {
        (
            validation.batches_for_epoch(
                SEQUENCE_LENGTH,
                VALIDATION_BATCH_SIZE,
                VALIDATION_SAMPLE_SEED,
                0,
                device,
            )?,
            true,
        )
    } else {
        (
            validation.sampled_batches(
                SEQUENCE_LENGTH,
                VALIDATION_BATCH_SIZE,
                VALIDATION_SAMPLE_SEED,
                max_batches,
                device,
            )?,
            false,
        )
    };
    let (loss, valid_targets, batches) = evaluate_batches(model, batches)?;
    Ok(Evaluation {
        loss,
        valid_targets,
        batches,
        full_split,
        duration_seconds: started.elapsed().as_secs_f64(),
    })
}

fn unigram_entropy(validation: &octox::data::wiki::TokenizedDataset) -> f64 {
    let mut counts = vec![0_u64; VOCAB_SIZE];
    let mut total = 0_u64;
    for document in 0..validation.document_count() {
        if let Some(tokens) = validation.document_tokens(document) {
            for &token in tokens.iter().filter(|&&token| token != PAD_ID) {
                counts[token as usize] += 1;
                total += 1;
            }
        }
    }
    if total == 0 {
        return 0.0;
    }
    counts
        .into_iter()
        .filter(|&count| count > 0)
        .map(|count| {
            let probability = count as f64 / total as f64;
            -probability * probability.ln()
        })
        .sum()
}

fn validation_selection_hash(artifact_sha256: &str, seed: u64, windows: usize) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"OctoX fixed validation selection v1\0");
    hasher.update(artifact_sha256.as_bytes());
    hasher.update(seed.to_le_bytes());
    hasher.update((SEQUENCE_LENGTH as u64).to_le_bytes());
    hasher.update((VALIDATION_BATCH_SIZE as u64).to_le_bytes());
    hasher.update((windows as u64).to_le_bytes());
    format!("{:x}", hasher.finalize())
}

fn write_failure_report(run: &ActiveRun, reason: &str) -> AppResult<()> {
    let path = run.output_dir.join("failure.json");
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(
        &mut writer,
        &serde_json::json!({
            "status": "failed",
            "run_id": run.run_id,
            "failure_reason": reason,
            "last_successful_step": run.last_successful_step,
            "latest_valid_checkpoint_step": run.latest_checkpoint_step,
            "failure_timestamp_utc": utc_timestamp()?,
        }),
    )?;
    writer.flush()?;
    Ok(())
}

fn log_non_finite_step(
    csv: &mut impl Write,
    jsonl: &mut impl Write,
    started: Instant,
    run_id: &str,
    step: usize,
    checkpoint_step: usize,
    checkpoint_persisted: bool,
    epoch: u64,
    train_loss: Option<f64>,
    gradient_norm: Option<f64>,
    target_count: u64,
    trained_target_tokens: u64,
    training_seconds: f64,
    step_duration_seconds: f64,
    status: &'static str,
) -> AppResult<()> {
    let memory = memory_snapshot();
    if let Some(error) = &memory.error {
        eprintln!("CUDA memory observation unavailable at step {step}: {error}");
    }
    let row = MetricRow {
        run_id: run_id.to_owned(),
        checkpoint_identity: format!("{run_id}#step-{checkpoint_step:06}"),
        checkpoint_persisted,
        step,
        epoch,
        train_loss,
        validation_loss: None,
        validation_perplexity: None,
        validation_targets: None,
        validation_duration_seconds: None,
        gradient_norm,
        gradient_norm_before_clip: gradient_norm,
        gradient_norm_after_clip: gradient_norm,
        effective_learning_rate: None,
        forward_seconds: None,
        loss_seconds: None,
        backward_seconds: None,
        grad_norm_seconds: None,
        optimizer_seconds: None,
        non_pad_targets_processed: target_count,
        cumulative_non_pad_targets_processed: trained_target_tokens,
        targets_per_second: (training_seconds > 0.0)
            .then_some(trained_target_tokens as f64 / training_seconds),
        step_duration_seconds: Some(step_duration_seconds),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        cuda_process_memory_mib: memory.process_memory_mib,
        cuda_device_memory_used_mib: memory.device_used_mib,
        cuda_device_memory_free_mib: memory.device_free_mib,
        cuda_memory_observation_error: memory.error,
        status,
    };
    write_metric_row(csv, jsonl, &row)
}

fn next_train_batch<'a>(
    dataset: &'a octox::data::wiki::TokenizedDataset,
    device: &Device,
    batch_size: usize,
    shuffle_seed: u64,
    epoch: &mut u64,
    batches: &mut octox::data::wiki::EpochBatchIterator<'a>,
) -> AppResult<(Tensor<2, Int>, u64)> {
    if let Some(batch) = batches.next_with_target_count() {
        return Ok(batch);
    }
    *epoch = epoch
        .checked_add(1)
        .ok_or("training epoch counter overflowed")?;
    *batches =
        dataset.batches_for_epoch(SEQUENCE_LENGTH, batch_size, shuffle_seed, *epoch, device)?;
    batches
        .next_with_target_count()
        .ok_or_else(|| "training split produced no batches".into())
}

fn run() -> AppResult<()> {
    let mut active_run = None;
    let result = run_inner(&mut active_run);
    if let Err(error) = result {
        if let Some(run) = &active_run {
            if let Err(report_error) = write_failure_report(run, &error.to_string()) {
                eprintln!("could not write failure report: {report_error}");
            }
        }
        return Err(error);
    }
    Ok(())
}

fn run_inner(active_run: &mut Option<ActiveRun>) -> AppResult<()> {
    let mut options = parse_options()?;
    let octonion_forward_kernel = match std::env::var("OCTOX_OCTONION_FORWARD_KERNEL") {
        Ok(v) => v,
        Err(_) => {
            let v = default_octonion_forward_kernel();
            println!("INFO: OCTOX_OCTONION_FORWARD_KERNEL not set, defaulting to {v}");
            v
        }
    };
    if octonion_forward_kernel != "baseline"
        && octonion_forward_kernel != "tiled"
        && octonion_forward_kernel != "dense_fp16"
    {
        return Err("OCTOX_OCTONION_FORWARD_KERNEL must be baseline, tiled, or dense_fp16".into());
    }
    let octonion_dw_kernel = match std::env::var("OCTOX_OCTONION_DW_KERNEL") {
        Ok(v) => v,
        Err(_) => {
            let v = default_octonion_forward_kernel();
            println!("INFO: OCTOX_OCTONION_DW_KERNEL not set, defaulting to {v}");
            v
        }
    };
    if octonion_dw_kernel != "baseline"
        && octonion_dw_kernel != "tiled"
        && octonion_dw_kernel != "dense_fp16"
    {
        return Err("OCTOX_OCTONION_DW_KERNEL must be baseline, tiled, or dense_fp16".into());
    }
    unsafe {
        std::env::set_var("OCTOX_OCTONION_FORWARD_KERNEL", &octonion_forward_kernel);
        std::env::set_var("OCTOX_OCTONION_DW_KERNEL", &octonion_dw_kernel);
    }
    let manifest = load_manifest(&options.data_dir)?;
    if manifest.vocabulary_size != VOCAB_SIZE
        || manifest.windowing.sequence_length != SEQUENCE_LENGTH
        || manifest.special_tokens.pad != PAD_ID
    {
        return Err(
            "processed dataset does not match the pilot vocabulary/window/PAD config".into(),
        );
    }
    let dataset_identity = dataset_identity(&options.data_dir, &manifest)?;
    let (_, train) = load_dataset(&options.data_dir, DatasetSplit::Train)?;
    let (_, validation) = load_dataset(&options.data_dir, DatasetSplit::Validation)?;
    let batches_per_epoch = train.batch_count(SEQUENCE_LENGTH, options.batch_size)?;
    if let Some(epochs) = options.epochs {
        options.updates = epochs
            .checked_mul(batches_per_epoch)
            .ok_or("epoch target exceeds update-count capacity")?;
    }

    let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let created_unix_seconds = now.as_secs();
    let start_timestamp_utc = utc_timestamp()?;
    let versions = runtime_versions();
    let run_id = format!(
        "octox-{}-{}-{}",
        now.as_nanos(),
        std::process::id(),
        options.seed
    );

    let (validation_sample_windows, validation_sample_targets, validation_sample_sha256) =
        validation.sampled_window_fingerprint(
            SEQUENCE_LENGTH,
            VALIDATION_BATCH_SIZE,
            VALIDATION_SAMPLE_SEED,
            options.validation_batches, // 0 = весь сплит
        )?;

    let config = RunConfig {
        stage: options.stage.clone(),
        run_id: run_id.clone(),
        start_timestamp_utc,
        created_unix_seconds,
        source_sha256: manifest.source_sha256.clone(),
        train_artifact_sha256: manifest.train.artifact_sha256.clone(),
        validation_artifact_sha256: manifest.validation.artifact_sha256.clone(),
        manifest_sha256: dataset_identity.manifest_sha256.clone(),
        tokenizer_sha256: manifest.tokenizer_sha256.clone(),
        split_seed: manifest.split_seed,
        epoch_shuffle: "SplitMix64 + Fisher-Yates; run seed mixed with epoch".to_owned(),
        seed: options.seed,
        vocab_size: VOCAB_SIZE,
        d_model: D_MODEL,
        heads: HEADS,
        d_ff: D_FF,
        layers: LAYERS,
        sequence_length: SEQUENCE_LENGTH,
        batch_size: options.batch_size,
        max_updates: options.updates,
        optimizer: "Burn AdamW".to_owned(),
        learning_rate: options.learning_rate,
        warmup_steps: options.warmup_steps,
        min_lr_ratio: options.min_lr_ratio,
        learning_rate_is_experimental_candidate: true,
        weight_decay: options.weight_decay,
        weight_decay_is_experimental_candidate: true,
        validation_interval_updates: options.validation_interval,
        validation_batches: if options.validation_batches == 0 {
            "full validation split, fixed source order, fixed batch size 8, no optimizer updates".to_owned()
        } else {
            format!(
                "{} deterministic shuffled validation batches of size 8 per check, no optimizer updates",
                options.validation_batches
            )
        },
        pad_token_id: PAD_ID,
        device: "CUDA FP32, device 0".to_owned(),
        initialization:
            "CUDA device RNG seeded before construction; token/position embeddings and LM head Normal(0, 0.02); Octonion weights Uniform(-1/sqrt(in_features), +1/sqrt(in_features))"
                .to_owned(),
        resumed_from: options
            .resume_from
            .as_ref()
            .map(|path| path.display().to_string()),
        precision: "FP32".to_owned(),
        architecture: "decoder-only; learned absolute positions; pre-RMSNorm (epsilon 1e-6); fused Octonion QKV D->3D; causal scaled dot-product attention; Octonion attention output; Octonion FFN D->4D->D with GELU; residual connections; independent dense bias-free LM head; embeddings and LM head initialized Normal(0, 0.02); Octonion weights initialized Uniform(-1/sqrt(in_features), +1/sqrt(in_features))".to_owned(),
        octonion_forward_kernel: octonion_forward_kernel.clone(),
        octonion_dw_kernel: octonion_dw_kernel.clone(),
        adamw_beta_1: 0.9,
        adamw_beta_2: options.beta_2,
        adamw_epsilon: 1e-5,
        adamw_amsgrad: false,
        adamw_cautious_weight_decay: false,
        gradient_clipping: Some(format!("global_norm:{}", options.grad_clip)),
        exclude_weight_decay_from_embeddings_norms_and_lm_head: options.exclude_weight_decay,
        cuda_rng_seed_source: "Burn CUDA autodiff device seed(options.seed) before model construction".to_owned(),
        validation_sample_seed: VALIDATION_SAMPLE_SEED,
        validation_sample_windows,
        validation_sample_targets,
        validation_sample_sha256,
        validation_unigram_entropy_nats: unigram_entropy(&validation),
        git_commit: versions.git_commit,
        rustc_version: versions.rustc,
        cuda_toolkit_version: versions.cuda_toolkit,
        cuda_driver_version: versions.cuda_driver,
        cuda_device_name: versions.cuda_device,
        cudarc_cuda_version_override: versions.cudarc_override,
        burn_version: "0.22.1".to_owned(),
        cubecl_version: "0.11.4".to_owned(),
        cubecl_cuda_version: "0.11.4".to_owned(),
        safety_stop_policy: "Stop for non-finite train loss, gradient norm, or model parameters; also stop after two consecutive validation checks exceed twice the best finite validation loss observed so far.".to_owned(),
    };

    let resume_metadata = options
        .resume_from
        .as_deref()
        .map(read_checkpoint_metadata)
        .transpose()?;
    let completed_updates = if let Some(metadata) = &resume_metadata {
        validate_resume_config(
            &metadata.run_config,
            &config,
            options.allow_resume_lr_change,
        )?;
        if metadata.dataset != dataset_identity {
            return Err("resume checkpoint dataset/tokenizer identity does not match".into());
        }
        if metadata.completed_updates > options.updates {
            return Err("resume checkpoint is beyond the requested total update target".into());
        }
        let expected_position = sampler_position(
            metadata.completed_updates,
            train.batch_count(SEQUENCE_LENGTH, options.batch_size)?,
        )?;
        if metadata.sampler_position != expected_position {
            return Err("checkpoint sampler position does not match its training step".into());
        }
        metadata.completed_updates
    } else {
        0
    };
    options.output_dir = create_output_dir(&options.output_dir)?;
    *active_run = Some(ActiveRun {
        output_dir: options.output_dir.clone(),
        run_id: run_id.clone(),
        last_successful_step: completed_updates,
        latest_checkpoint_step: None,
    });

    let device = Device::cuda(0).autodiff();
    device.seed(options.seed);
    let mut model_config = OctonionTransformerConfig::small();
    model_config.vocab_size = VOCAB_SIZE;
    model_config.d_model = D_MODEL;
    model_config.n_heads = HEADS;
    model_config.seq_len = SEQUENCE_LENGTH;
    model_config.d_ff = D_FF;
    model_config.n_layers = LAYERS;
    model_config.pad_token_id = PAD_ID as usize;
    model_config.validate()?;
    let (mut model, mut optimizer) = if let (Some(checkpoint_path), Some(metadata)) =
        (options.resume_from.as_deref(), resume_metadata.as_ref())
    {
        let model = OctonionTransformer::new(model_config, &device)?
            .try_load_file(checkpoint_path.join("model.bpk"))?
            .train();
        let model = restore_parameter_ids(model, &metadata.parameter_ids)?;
        let optimizer = build_optimizer(&options).load(checkpoint_path.join("optimizer.bpk"))?;
        (model, optimizer)
    } else {
        let model = OctonionTransformer::new(model_config, &device)?.train();
        let optimizer = build_optimizer(&options);
        (model, optimizer)
    };
    let start_position = resume_metadata
        .as_ref()
        .map(|metadata| metadata.sampler_position.clone())
        .unwrap_or(SamplerPosition {
            next_epoch: 0,
            next_batch_index: 0,
        });
    write_run_config(&options.output_dir.join("run.json"), &config)?;

    let csv_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(options.output_dir.join("metrics.csv"))?;
    let mut csv = BufWriter::new(csv_file);
    writeln!(
        csv,
        "run_id,checkpoint_identity,checkpoint_persisted,step,epoch,train_loss,\
         validation_loss,validation_perplexity,validation_targets,validation_duration_seconds,\
         gradient_norm,gradient_norm_before_clip,gradient_norm_after_clip,effective_learning_rate,\
         forward_seconds,loss_seconds,backward_seconds,grad_norm_seconds,optimizer_seconds,\
         non_pad_targets_processed,cumulative_non_pad_targets_processed,\
         targets_per_second,step_duration_seconds,elapsed_seconds,\
         cuda_process_memory_mib,cuda_device_memory_used_mib,cuda_device_memory_free_mib,\
         cuda_memory_observation_error,status"
    )?;
    let jsonl_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(options.output_dir.join("metrics.jsonl"))?;
    let mut jsonl = BufWriter::new(jsonl_file);

    let mut warmup_batches = train.batches_for_epoch(
        SEQUENCE_LENGTH,
        options.batch_size,
        options.seed,
        start_position.next_epoch,
        &device,
    )?;
    warmup_batches.skip_batches(start_position.next_batch_index)?;
    let warmup = warmup_batches
        .next()
        .ok_or("training split produced no warmup batch at sampler position")?;
    let initial_model = model.valid();
    let warmup_logits = initial_model.forward(warmup.clone())?;
    let initial_train_loss = f64::from(read_float_scalar(
        initial_model.next_token_loss(warmup_logits, warmup)?,
    )?);
    if !initial_train_loss.is_finite() || !parameters_are_finite(&model)? {
        return Err("initial model or initial training loss is non-finite".into());
    }

    let started = Instant::now();
    checkpoint(
        &options.output_dir,
        completed_updates,
        &model,
        &optimizer,
        &config,
        &dataset_identity,
        batches_per_epoch,
    )?;
    if let Some(run) = active_run.as_mut() {
        run.latest_checkpoint_step = Some(completed_updates);
    }
    let initial_checkpoint_metadata = read_checkpoint_metadata(
        &options
            .output_dir
            .join(format!("checkpoint-{completed_updates:06}")),
    )?;
    let initial_model_checkpoint_identity = format!(
        "{} (model sha256 {})",
        initial_checkpoint_metadata.checkpoint_identity, initial_checkpoint_metadata.model_sha256
    );

    let initial_validation = evaluate(&model, &validation, &device, options.validation_batches)?;
    if !initial_validation.loss.is_finite() {
        return Err("initial validation loss is non-finite".into());
    }
    let initial_validation_record = ValidationRecord {
        step: completed_updates,
        loss: initial_validation.loss,
        perplexity: initial_validation.loss.exp(),
        valid_targets: initial_validation.valid_targets,
        batches: initial_validation.batches,
        full_split: initial_validation.full_split,
        duration_seconds: initial_validation.duration_seconds,
    };
    let mut validation_history = vec![initial_validation_record];
    let mut best_validation_loss = initial_validation.loss;
    let mut best_validation_step = completed_updates;
    let mut divergence_streak = 0_u8;
    let mut max_cuda_process_memory_mib = None;
    let initial_memory = memory_snapshot();
    if let Some(memory) = initial_memory.process_memory_mib {
        max_cuda_process_memory_mib = Some(memory);
    }
    if let Some(error) = &initial_memory.error {
        eprintln!("CUDA memory observation unavailable at initial evaluation: {error}");
    }
    let initial_row = MetricRow {
        run_id: run_id.clone(),
        checkpoint_identity: initial_checkpoint_metadata.checkpoint_identity,
        checkpoint_persisted: true,
        step: completed_updates,
        epoch: start_position.next_epoch,
        train_loss: Some(initial_train_loss),
        validation_loss: Some(initial_validation.loss),
        validation_perplexity: Some(initial_validation.loss.exp()),
        validation_targets: Some(initial_validation.valid_targets),
        validation_duration_seconds: Some(initial_validation.duration_seconds),
        gradient_norm: None,
        gradient_norm_before_clip: None,
        gradient_norm_after_clip: None,
        effective_learning_rate: None,
        forward_seconds: None,
        loss_seconds: None,
        backward_seconds: None,
        grad_norm_seconds: None,
        optimizer_seconds: None,
        non_pad_targets_processed: 0,
        cumulative_non_pad_targets_processed: 0,
        targets_per_second: None,
        step_duration_seconds: Some(0.0),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        cuda_process_memory_mib: initial_memory.process_memory_mib,
        cuda_device_memory_used_mib: initial_memory.device_used_mib,
        cuda_device_memory_free_mib: initial_memory.device_free_mib,
        cuda_memory_observation_error: initial_memory.error,
        status: "initial_evaluation",
    };
    write_metric_row(&mut csv, &mut jsonl, &initial_row)?;

    let mut training_seconds = 0.0_f64;
    let mut trained_target_tokens = 0_u64;
    let mut final_train_loss = initial_train_loss;
    let mut epoch = start_position.next_epoch;
    let mut batches = train.batches_for_epoch(
        SEQUENCE_LENGTH,
        options.batch_size,
        options.seed,
        epoch,
        &device,
    )?;
    batches.skip_batches(start_position.next_batch_index)?;
    let mut checkpoint_steps = vec![completed_updates];

    println!(
        "Starting updates {}..={} (batches_per_epoch={batches_per_epoch}, epochs_target={:?}): \
         vocab={VOCAB_SIZE}, d_model={D_MODEL}, layers={LAYERS}, batch={}, \
         seq={SEQUENCE_LENGTH}, validation_batches={} (0=full), octonion_forward_kernel={}, \
         octonion_dw_kernel={}, AdamW lr={} wd={} seed={} run_id={}",
        completed_updates + 1,
        options.updates,
        options.epochs,
        options.batch_size,
        options.validation_batches,
        octonion_forward_kernel,
        octonion_dw_kernel,
        options.learning_rate,
        options.weight_decay,
        options.seed,
        run_id
    );
    for step in completed_updates + 1..=options.updates {
        let batch_started = Instant::now();
        let (tokens, target_count) = next_train_batch(
            &train,
            &device,
            options.batch_size,
            options.seed,
            &mut epoch,
            &mut batches,
        )?;
        if target_count == 0 {
            return Err(format!("training batch at step {step} contains no targets").into());
        }
        let forward_started = Instant::now();
        let logits = model.forward(tokens.clone())?;
        let forward_seconds = forward_started.elapsed().as_secs_f64();
        let loss_started = Instant::now();
        let loss = model.next_token_loss(logits, tokens)?;
        // Do not read the loss back to the host yet. The scalar read synchronizes
        // the CUDA stream; enqueue backward and the gradient-norm reduction first
        // so their work can overlap the host-side gap that the loss read creates.
        let loss_for_value = loss.clone();

        let backward_started = Instant::now();
        let mut gradients = loss.backward();
        let backward_seconds = backward_started.elapsed().as_secs_f64();
        let grad_norm_started = Instant::now();
        let (gradient_norm_before_clip, gradient_norm_after_clip) =
            clip_global_gradient_norm(&model, &mut gradients, options.grad_clip)?;
        let grad_norm_seconds = grad_norm_started.elapsed().as_secs_f64();
        // gradient_norm() has already synchronized the device to obtain its
        // scalar. Reading loss after that synchronization avoids an additional
        // blocking CUDA event wait on the hot path.
        let loss_value = read_float_scalar(loss_for_value)?;
        let loss_seconds =
            (loss_started.elapsed().as_secs_f64() - backward_seconds - grad_norm_seconds).max(0.0);
        if !loss_value.is_finite() {
            let step_duration = batch_started.elapsed().as_secs_f64();
            let prior_is_finite = parameters_are_finite(&model)?;
            let checkpoint_persisted = if prior_is_finite {
                checkpoint_if_missing(
                    &options.output_dir,
                    step - 1,
                    &model,
                    &optimizer,
                    &config,
                    &dataset_identity,
                    batches_per_epoch,
                )?;
                if !checkpoint_steps.contains(&(step - 1)) {
                    checkpoint_steps.push(step - 1);
                }
                if let Some(run) = active_run.as_mut() {
                    run.latest_checkpoint_step = Some(step - 1);
                }
                true
            } else {
                false
            };
            let persisted_step = if checkpoint_persisted {
                step - 1
            } else {
                active_run
                    .as_ref()
                    .and_then(|run| run.latest_checkpoint_step)
                    .unwrap_or(completed_updates)
            };
            log_non_finite_step(
                &mut csv,
                &mut jsonl,
                started,
                &run_id,
                step,
                persisted_step,
                checkpoint_persisted,
                epoch,
                None,
                None,
                target_count,
                trained_target_tokens,
                training_seconds,
                step_duration,
                "non_finite_training_loss",
            )?;
            return Err(format!("non-finite training loss at step {step}").into());
        }
        let gradient_norm_value = gradient_norm_before_clip;
        if !gradient_norm_value.is_finite() {
            let step_duration = batch_started.elapsed().as_secs_f64();
            let checkpoint_persisted = parameters_are_finite(&model)?;
            if checkpoint_persisted {
                checkpoint_if_missing(
                    &options.output_dir,
                    step - 1,
                    &model,
                    &optimizer,
                    &config,
                    &dataset_identity,
                    batches_per_epoch,
                )?;
                if !checkpoint_steps.contains(&(step - 1)) {
                    checkpoint_steps.push(step - 1);
                }
                if let Some(run) = active_run.as_mut() {
                    run.latest_checkpoint_step = Some(step - 1);
                }
            }
            let persisted_step = if checkpoint_persisted {
                step - 1
            } else {
                active_run
                    .as_ref()
                    .and_then(|run| run.latest_checkpoint_step)
                    .unwrap_or(completed_updates)
            };
            log_non_finite_step(
                &mut csv,
                &mut jsonl,
                started,
                &run_id,
                step,
                persisted_step,
                checkpoint_persisted,
                epoch,
                Some(f64::from(loss_value)),
                None,
                target_count,
                trained_target_tokens,
                training_seconds,
                step_duration,
                "non_finite_gradient",
            )?;
            return Err(format!("non-finite gradient norm at step {step}").into());
        }
        let gradients = GradientsParams::from_grads(gradients, &model);
        let effective_lr = effective_learning_rate(
            options.learning_rate,
            options.warmup_steps,
            options.updates,
            step,
            options.min_lr_ratio,
        );
        let optimizer_started = Instant::now();
        model = optimizer.step(effective_lr, model, gradients);
        let optimizer_seconds = optimizer_started.elapsed().as_secs_f64();
        let check_parameters = step % PARAMETER_FINITE_CHECK_INTERVAL == 0
            || step % options.validation_interval == 0
            || step % 500 == 0
            || step % batches_per_epoch == 0
            || step == options.updates;
        if check_parameters && !parameters_are_finite(&model)? {
            let step_seconds = batch_started.elapsed().as_secs_f64();
            let latest_checkpoint_step = active_run
                .as_ref()
                .and_then(|run| run.latest_checkpoint_step);
            let persisted_step = latest_checkpoint_step.unwrap_or(completed_updates);
            log_non_finite_step(
                &mut csv,
                &mut jsonl,
                started,
                &run_id,
                step,
                persisted_step,
                latest_checkpoint_step.is_some(),
                epoch,
                Some(f64::from(loss_value)),
                Some(f64::from(gradient_norm_value)),
                target_count,
                trained_target_tokens,
                training_seconds,
                step_seconds,
                "non_finite_model_parameters",
            )?;
            return Err(format!("non-finite model parameters after update {step}").into());
        }
        let step_seconds = batch_started.elapsed().as_secs_f64();
        training_seconds += step_seconds;
        trained_target_tokens = trained_target_tokens
            .checked_add(target_count)
            .ok_or("cumulative non-PAD target count overflowed")?;
        final_train_loss = f64::from(loss_value);
        if let Some(run) = active_run.as_mut() {
            run.last_successful_step = step;
        }
        let targets_per_second = trained_target_tokens as f64 / training_seconds;
        let is_validation_step = step % options.validation_interval == 0 || step == options.updates;
        let evaluation = if is_validation_step {
            match evaluate(&model, &validation, &device, options.validation_batches) {
                Ok(evaluation) => Some(evaluation),
                Err(error) => {
                    checkpoint_if_missing(
                        &options.output_dir,
                        step,
                        &model,
                        &optimizer,
                        &config,
                        &dataset_identity,
                        batches_per_epoch,
                    )?;
                    if !checkpoint_steps.contains(&step) {
                        checkpoint_steps.push(step);
                    }
                    if let Some(run) = active_run.as_mut() {
                        run.latest_checkpoint_step = Some(step);
                    }
                    log_non_finite_step(
                        &mut csv,
                        &mut jsonl,
                        started,
                        &run_id,
                        step,
                        step,
                        true,
                        epoch,
                        Some(f64::from(loss_value)),
                        Some(f64::from(gradient_norm_value)),
                        target_count,
                        trained_target_tokens,
                        training_seconds,
                        step_seconds,
                        "validation_failed",
                    )?;
                    return Err(error);
                }
            }
        } else {
            None
        };
        let evaluation = evaluation.map(|evaluation| {
            if evaluation.loss > best_validation_loss * 2.0 {
                divergence_streak = divergence_streak.saturating_add(1);
            } else {
                divergence_streak = 0;
            }
            if evaluation.loss < best_validation_loss {
                best_validation_loss = evaluation.loss;
                best_validation_step = step;
            }
            validation_history.push(ValidationRecord {
                step,
                loss: evaluation.loss,
                perplexity: evaluation.loss.exp(),
                valid_targets: evaluation.valid_targets,
                batches: evaluation.batches,
                full_split: evaluation.full_split,
                duration_seconds: evaluation.duration_seconds,
            });
            evaluation
        });
        if divergence_streak >= 2 {
            checkpoint_if_missing(
                &options.output_dir,
                step,
                &model,
                &optimizer,
                &config,
                &dataset_identity,
                batches_per_epoch,
            )?;
            if !checkpoint_steps.contains(&step) {
                checkpoint_steps.push(step);
            }
            if let Some(run) = active_run.as_mut() {
                run.latest_checkpoint_step = Some(step);
            }
        }

        let save_checkpoint = step % 500 == 0
            || step == options.updates
            || step % batches_per_epoch == 0
            || divergence_streak >= 2;
        if save_checkpoint {
            checkpoint_if_missing(
                &options.output_dir,
                step,
                &model,
                &optimizer,
                &config,
                &dataset_identity,
                batches_per_epoch,
            )?;
            if !checkpoint_steps.contains(&step) {
                checkpoint_steps.push(step);
            }
            if let Some(run) = active_run.as_mut() {
                run.latest_checkpoint_step = Some(step);
            }
        }

        let memory = if evaluation.is_some() || save_checkpoint {
            memory_snapshot()
        } else {
            MemorySnapshot::default()
        };
        if let Some(memory) = memory.process_memory_mib {
            max_cuda_process_memory_mib =
                Some(max_cuda_process_memory_mib.map_or(memory, |prior: u64| prior.max(memory)));
        }
        if let Some(error) = &memory.error {
            eprintln!("CUDA memory observation unavailable at step {step}: {error}");
        }
        let validation = evaluation.as_ref();
        let row = MetricRow {
            run_id: run_id.clone(),
            checkpoint_identity: format!("{run_id}#step-{step:06}"),
            checkpoint_persisted: save_checkpoint,
            step,
            epoch,
            train_loss: Some(f64::from(loss_value)),
            validation_loss: validation.map(|evaluation| evaluation.loss),
            validation_perplexity: validation.map(|evaluation| evaluation.loss.exp()),
            validation_targets: validation.map(|evaluation| evaluation.valid_targets),
            validation_duration_seconds: validation.map(|evaluation| evaluation.duration_seconds),
            gradient_norm: Some(f64::from(gradient_norm_value)),
            gradient_norm_before_clip: Some(f64::from(gradient_norm_value)),
            gradient_norm_after_clip: Some(f64::from(gradient_norm_after_clip)),
            effective_learning_rate: Some(effective_lr),
            forward_seconds: Some(forward_seconds),
            loss_seconds: Some(loss_seconds),
            backward_seconds: Some(backward_seconds),
            grad_norm_seconds: Some(grad_norm_seconds),
            optimizer_seconds: Some(optimizer_seconds),
            non_pad_targets_processed: target_count,
            cumulative_non_pad_targets_processed: trained_target_tokens,
            targets_per_second: Some(targets_per_second),
            step_duration_seconds: Some(step_seconds),
            elapsed_seconds: started.elapsed().as_secs_f64(),
            cuda_process_memory_mib: memory.process_memory_mib,
            cuda_device_memory_used_mib: memory.device_used_mib,
            cuda_device_memory_free_mib: memory.device_free_mib,
            cuda_memory_observation_error: memory.error,
            status: if divergence_streak >= 2 {
                "safety_stop_validation_divergence"
            } else {
                "ok"
            },
        };
        write_metric_row(&mut csv, &mut jsonl, &row)?;
        show_training_progress(
            step,
            options.updates,
            batches_per_epoch,
            loss_value,
            targets_per_second,
            started.elapsed().as_secs_f64(),
            validation.is_some(),
        );
        if let Some(evaluation) = validation {
            println!(
                "step={step:>4} train_loss={loss_value:.5} validation_loss={:.5} \
                 perplexity={:.3} val_targets={} val_seconds={:.2} grad_norm={gradient_norm_value:.4e} \
                 targets/s={targets_per_second:.1} step_seconds={step_seconds:.2} elapsed={:.1}s \
                 cuda_process_mib={:?}",
                evaluation.loss,
                evaluation.loss.exp(),
                evaluation.valid_targets,
                evaluation.duration_seconds,
                started.elapsed().as_secs_f64(),
                memory.process_memory_mib
            );
        }
        if divergence_streak >= 2 {
            return Err(format!(
                "safety stop: validation loss exceeded twice the best loss for two consecutive validations at step {step}"
            )
            .into());
        }
    }

    let inventory_steps = {
        checkpoint_steps.sort_unstable();
        checkpoint_steps.dedup();
        checkpoint_steps.clone()
    };
    let inventory = checkpoint_inventory(
        &options.output_dir,
        &inventory_steps,
        &dataset_identity,
        &run_id,
        batches_per_epoch,
    )?;
    let final_validation = validation_history
        .last()
        .ok_or("missing final validation record")?;
    let all_requested_updates_completed = active_run
        .as_ref()
        .is_some_and(|run| run.last_successful_step == options.updates);
    let summary = serde_json::json!({
        "status": "completed",
        "all_requested_updates_completed": all_requested_updates_completed,
        "completed_updates": options.updates,
        "updates_this_invocation": options.updates - completed_updates,
        "requested_epochs": options.epochs,
        "batches_per_epoch": batches_per_epoch,
        "completed_epochs_at_target": options.updates / batches_per_epoch,
        "updates_into_epoch_at_target": options.updates % batches_per_epoch,
        "run_id": run_id,
        "seed": options.seed,
        "initial_train_loss": initial_train_loss,
        "final_train_loss": final_train_loss,
        "initial_validation_loss": validation_history.first().map(|record| record.loss),
        "final_validation_loss": final_validation.loss,
        "best_validation_loss": best_validation_loss,
        "best_validation_step": best_validation_step,
        "initial_validation_perplexity": validation_history.first().map(|record| record.perplexity),
        "final_validation_perplexity": final_validation.perplexity,
        "final_validation_full_split": final_validation.full_split,
        "final_validation_batches": final_validation.batches,
        "validation_policy": if options.validation_batches == 0 {
            "full split at each evaluation"
        } else {
            "deterministic shuffled subset at each evaluation"
        },
        "validation_curve": validation_history,
        "total_non_pad_targets_processed": trained_target_tokens,
        "average_training_targets_per_second": (training_seconds > 0.0)
            .then_some(trained_target_tokens as f64 / training_seconds),
        "training_time_seconds_excluding_validation_and_checkpoint_overhead": training_seconds,
        "total_elapsed_seconds": started.elapsed().as_secs_f64(),
        "max_observed_cuda_process_memory_mib": max_cuda_process_memory_mib,
        "initial_model_checkpoint_identity": initial_model_checkpoint_identity,
        "checkpoint_inventory": inventory,
        "generation_comparison_json": "generation_comparison.json",
        "generation_human_report": "generation_report.md",
        "run_config": "run.json",
        "metrics_csv": "metrics.csv",
        "metrics_jsonl": "metrics.jsonl",
        "throughput_definition": "cumulative non-PAD targets divided by summed per-update time; includes batch construction/upload, forward, backward, scalar metric readbacks, optimizer step, CUDA synchronization, and model-finiteness checks; excludes validation and checkpoint I/O",
        "limitations": [
            "CUDA RNG state is not serialized; no stochastic training operations occur after initialization, and sampler order derives from the recorded seed and cursor.",
            "A validation divergence stop is triggered only after two consecutive validation losses exceed twice the best finite validation loss observed so far."
        ],
        "deviations": [],
    });
    let summary_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(options.output_dir.join("summary.json"))?;
    let mut summary_writer = BufWriter::new(summary_file);
    serde_json::to_writer_pretty(&mut summary_writer, &summary)?;
    summary_writer.flush()?;
    println!(
        "Completed {} updates in {:.1}s; logs and checkpoints: {}",
        options.updates,
        started.elapsed().as_secs_f64(),
        options.output_dir.display()
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("octox_train failed: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod stage7_tests {
    use super::*;
    use std::sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    };

    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);
    static CUDA_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct ParameterSnapshot {
        values: Vec<Vec<f32>>,
    }

    impl ModuleVisitor for ParameterSnapshot {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            self.values.push(
                param
                    .val()
                    .try_into_data()
                    .expect("copy parameter to host for test")
                    .try_to_vec::<f32>()
                    .expect("read parameter values"),
            );
        }
    }

    fn snapshot(model: &OctonionTransformer) -> Vec<Vec<f32>> {
        let mut snapshot = ParameterSnapshot { values: Vec::new() };
        model.visit(&mut snapshot);
        snapshot.values
    }

    #[test]
    fn default_kernel_is_dense_fp16_when_unset() {
        unsafe {
            std::env::remove_var("OCTOX_OCTONION_FORWARD_KERNEL");
            std::env::remove_var("OCTOX_OCTONION_DW_KERNEL");
        }
        let fwd = std::env::var("OCTOX_OCTONION_FORWARD_KERNEL")
            .unwrap_or_else(|_| default_octonion_forward_kernel());
        let dw = std::env::var("OCTOX_OCTONION_DW_KERNEL")
            .unwrap_or_else(|_| default_octonion_forward_kernel());
        assert_eq!(fwd, "dense_fp16", "Forward kernel must default to dense_fp16");
        assert_eq!(dw, "dense_fp16", "DW kernel must default to dense_fp16");
    }

    fn assert_close(left: &[f32], right: &[f32], tolerance: f32) {
        assert_eq!(left.len(), right.len());
        for (index, (left, right)) in left.iter().zip(right).enumerate() {
            assert!(
                (left - right).abs() <= tolerance,
                "value {index} differs: {left} vs {right}"
            );
        }
    }

    fn assert_snapshots_close(left: &[Vec<f32>], right: &[Vec<f32>], tolerance: f32) {
        assert_eq!(left.len(), right.len());
        for (left, right) in left.iter().zip(right) {
            assert_close(left, right, tolerance);
        }
    }

    fn small_config() -> OctonionTransformerConfig {
        OctonionTransformerConfig {
            vocab_size: 32,
            d_model: 16,
            n_heads: 2,
            seq_len: 8,
            d_ff: 64,
            n_layers: 1,
            pad_token_id: 0,
        }
    }

    fn test_run_config(seed: u64, max_updates: usize) -> RunConfig {
        RunConfig {
            stage: "Stage 7 test".to_owned(),
            run_id: "stage7-test".to_owned(),
            start_timestamp_utc: "2026-01-01T00:00:00Z".to_owned(),
            created_unix_seconds: 1,
            source_sha256: "source".to_owned(),
            train_artifact_sha256: "train".to_owned(),
            validation_artifact_sha256: "validation".to_owned(),
            manifest_sha256: "manifest".to_owned(),
            tokenizer_sha256: "tokenizer".to_owned(),
            split_seed: 7,
            epoch_shuffle: "SplitMix64".to_owned(),
            seed,
            vocab_size: 32,
            d_model: 16,
            heads: 2,
            d_ff: 64,
            layers: 1,
            sequence_length: 8,
            batch_size: 2,
            max_updates,
            optimizer: "Burn AdamW".to_owned(),
            learning_rate: 0.001,
            learning_rate_is_experimental_candidate: true,
            weight_decay: 0.1,
            weight_decay_is_experimental_candidate: true,
            validation_interval_updates: 2,
            validation_batches: "fixed".to_owned(),
            pad_token_id: 0,
            device: "CUDA FP32".to_owned(),
            initialization: "seeded".to_owned(),
            resumed_from: None,
            precision: "FP32".to_owned(),
            architecture: "test".to_owned(),
            octonion_forward_kernel: "baseline".to_owned(),
            octonion_dw_kernel: "baseline".to_owned(),
            adamw_beta_1: 0.9,
            adamw_beta_2: 0.999,
            adamw_epsilon: 1e-5,
            adamw_amsgrad: false,
            adamw_cautious_weight_decay: false,
            gradient_clipping: None,
            git_commit: None,
            rustc_version: None,
            cuda_toolkit_version: None,
            cuda_driver_version: None,
            cuda_device_name: None,
            cudarc_cuda_version_override: None,
            burn_version: "0.22.1".to_owned(),
            cubecl_version: "0.11.4".to_owned(),
            cubecl_cuda_version: "0.11.4".to_owned(),
            safety_stop_policy: "test".to_owned(),
            warmup_steps: 0,
            min_lr_ratio: 1.0,
            exclude_weight_decay_from_embeddings_norms_and_lm_head: false,
            cuda_rng_seed_source: String::new(),
            validation_sample_seed: 0,
            validation_sample_windows: 0,
            validation_sample_targets: 0,
            validation_sample_sha256: String::new(),
            validation_unigram_entropy_nats: 0.0,
        }
    }

    fn test_dataset_identity() -> DatasetIdentity {
        DatasetIdentity {
            source_sha256: "source".to_owned(),
            train_artifact_sha256: "train".to_owned(),
            validation_artifact_sha256: "validation".to_owned(),
            manifest_sha256: "manifest".to_owned(),
            tokenizer_sha256: "tokenizer".to_owned(),
        }
    }

    fn test_batch(device: &Device, offset: usize) -> Tensor<2, Int> {
        let mut values = Vec::with_capacity(16);
        for index in 0..16 {
            let token = ((index + offset * 3) % 31 + 1) as i32;
            values.push(if index % 8 >= 6 && index / 8 == 1 {
                PAD_ID as i32
            } else {
                token
            });
        }
        Tensor::from_data(TensorData::new(values, [2, 8]), device)
    }

    fn one_update(
        model: OctonionTransformer,
        optimizer: &mut ModuleOptimizer,
        batch: Tensor<2, Int>,
    ) -> AppResult<(OctonionTransformer, f32, f32)> {
        let logits = model.forward(batch.clone())?;
        let loss = model.next_token_loss(logits, batch)?;
        let loss_for_value = loss.clone();
        let gradients = loss.backward();
        let norm = gradient_norm(&model, &gradients)?;
        // The norm read synchronizes the device, so fetch the loss afterward.
        let loss_value = read_float_scalar(loss_for_value)?;
        let gradients = GradientsParams::from_grads(gradients, &model);
        let model = optimizer.step(0.001, model, gradients);
        Ok((model, loss_value, norm))
    }

    fn final_loss(model: &OctonionTransformer, batch: Tensor<2, Int>) -> AppResult<f32> {
        let model = model.valid();
        let logits = model.forward(batch.clone())?;
        Ok(read_float_scalar(model.next_token_loss(logits, batch)?)?)
    }

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!(
            "octox-stage7-{}-{}",
            std::process::id(),
            NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[test]
    fn output_directory_allocation_never_overwrites_existing_runs() -> AppResult<()> {
        let parent = temp_dir();
        let base = parent.join("pilot");
        let first = create_output_dir(&base)?;
        fs::write(first.join("sentinel"), "preserve")?;
        let second = create_output_dir(&base)?;

        assert_eq!(first, base);
        assert_eq!(second, parent.join("pilot_001"));
        assert_eq!(fs::read_to_string(first.join("sentinel"))?, "preserve");
        assert!(second.is_dir());
        fs::remove_dir_all(parent)?;
        Ok(())
    }

    #[test]
    fn legacy_run_config_defaults_run_identity_and_resumes_with_new_identity() -> AppResult<()> {
        let mut saved_config = test_run_config(2026, 8);
        saved_config.stage = "OctoX Stage 6C/7A Wikipedia training pilot".to_owned();
        let mut saved_value = serde_json::to_value(saved_config)?;
        let saved_object = saved_value
            .as_object_mut()
            .expect("run config is an object");
        for field in [
            "run_id",
            "start_timestamp_utc",
            "precision",
            "architecture",
            "adamw_beta_1",
            "adamw_beta_2",
            "adamw_epsilon",
            "adamw_amsgrad",
            "adamw_cautious_weight_decay",
            "gradient_clipping",
            "git_commit",
            "rustc_version",
            "cuda_toolkit_version",
            "cuda_driver_version",
            "cuda_device_name",
            "cudarc_cuda_version_override",
            "burn_version",
            "cubecl_version",
            "cubecl_cuda_version",
            "safety_stop_policy",
        ] {
            saved_object.remove(field);
        }
        let saved: RunConfig = serde_json::from_value(saved_value)?;
        assert!(saved.run_id.is_empty());

        let mut current = test_run_config(2026, 12);
        current.stage = "OctoX Stage 8A controlled Wikipedia training".to_owned();
        current.run_id = "fresh-run".to_owned();
        current.created_unix_seconds = 42;
        current.resumed_from = Some("old/checkpoint".to_owned());
        validate_resume_config(&saved, &current, false)?;
        Ok(())
    }

    #[test]
    fn metric_rows_include_required_rates_counts_and_checkpoint_identity() -> AppResult<()> {
        let row = MetricRow {
            run_id: "run-1".to_owned(),
            checkpoint_identity: "run-1#step-000007".to_owned(),
            checkpoint_persisted: false,
            step: 7,
            epoch: 0,
            train_loss: Some(1.25),
            validation_loss: Some(1.5),
            validation_perplexity: Some(1.5_f64.exp()),
            validation_targets: Some(20),
            validation_duration_seconds: Some(0.5),
            gradient_norm: Some(0.75),
            gradient_norm_before_clip: Some(0.75),
            gradient_norm_after_clip: Some(0.75),
            effective_learning_rate: Some(0.001),
            forward_seconds: Some(0.1),
            loss_seconds: Some(0.2),
            backward_seconds: Some(0.3),
            grad_norm_seconds: Some(0.01),
            optimizer_seconds: Some(0.02),
            non_pad_targets_processed: 123,
            cumulative_non_pad_targets_processed: 456,
            targets_per_second: Some(456.0),
            step_duration_seconds: Some(1.0),
            elapsed_seconds: 12.5,
            cuda_process_memory_mib: Some(100),
            cuda_device_memory_used_mib: Some(200),
            cuda_device_memory_free_mib: Some(300),
            cuda_memory_observation_error: None,
            status: "ok",
        };
        let mut csv = Vec::new();
        write_csv_row(&mut csv, &row)?;
        let csv = String::from_utf8(csv)?;
        let fields = csv.trim_end().split(',').collect::<Vec<_>>();
        assert_eq!(fields.len(), 29);
        assert_eq!(fields[0], row.run_id);
        assert_eq!(fields[1], row.checkpoint_identity);
        assert_eq!(fields[2], "false");

        let json = serde_json::to_value(row)?;
        for field in [
            "run_id",
            "checkpoint_identity",
            "checkpoint_persisted",
            "train_loss",
            "validation_loss",
            "validation_perplexity",
            "validation_targets",
            "validation_duration_seconds",
            "gradient_norm",
            "non_pad_targets_processed",
            "cumulative_non_pad_targets_processed",
            "targets_per_second",
            "step_duration_seconds",
            "elapsed_seconds",
            "gradient_norm",
            "gradient_norm_before_clip",
            "gradient_norm_after_clip",
            "effective_learning_rate",
            "forward_seconds",
            "loss_seconds",
            "backward_seconds",
            "grad_norm_seconds",
            "optimizer_seconds",
            "non_pad_targets_processed",
        ] {
            assert!(json.get(field).is_some(), "missing metric field {field}");
        }
        Ok(())
    }

    #[test]
    fn model_parameter_finiteness_check_runs_on_cuda() -> AppResult<()> {
        let _guard = CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(88_081);
        let model = OctonionTransformer::new(small_config(), &device)?.train();
        assert!(parameters_are_finite(&model)?);
        Ok(())
    }

    #[test]
    fn deterministic_training_resume_restores_model_optimizer_and_sampler() -> AppResult<()> {
        let _guard = CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let config = small_config();
        let run_config = test_run_config(2026, 4);
        let dataset = test_dataset_identity();
        let checkpoint_root = temp_dir();
        fs::create_dir_all(&checkpoint_root)?;

        let device = Device::cuda(0).autodiff();
        device.seed(run_config.seed);
        let mut uninterrupted = OctonionTransformer::new(config.clone(), &device)?.train();
        let initial_parameters = snapshot(&uninterrupted);
        let initial_ids = parameter_ids(&uninterrupted);
        let mut uninterrupted_optimizer = AdamWConfig::new().with_weight_decay(0.1).init();
        let mut reference_metrics = Vec::new();
        for step in 1..=2 {
            let (model, loss, norm) = one_update(
                uninterrupted,
                &mut uninterrupted_optimizer,
                test_batch(&device, step),
            )?;
            uninterrupted = model;
            reference_metrics.push((loss, norm));
        }
        checkpoint(
            &checkpoint_root,
            2,
            &uninterrupted,
            &uninterrupted_optimizer,
            &run_config,
            &dataset,
            5,
        )?;

        for step in 3..=4 {
            let (model, loss, norm) = one_update(
                uninterrupted,
                &mut uninterrupted_optimizer,
                test_batch(&device, step),
            )?;
            uninterrupted = model;
            reference_metrics.push((loss, norm));
        }
        let expected_parameters = snapshot(&uninterrupted);
        let expected_optimizer_tensors = uninterrupted_optimizer.to_record().len();
        let expected_loss = final_loss(&uninterrupted, test_batch(&device, 5))?;

        device.seed(run_config.seed);
        let mut repeated = OctonionTransformer::new(config.clone(), &device)?.train();
        assert_snapshots_close(&initial_parameters, &snapshot(&repeated), 0.0);
        repeated = restore_parameter_ids(repeated, &initial_ids)?;
        let mut repeated_optimizer = AdamWConfig::new().with_weight_decay(0.1).init();
        let mut repeated_metrics = Vec::new();
        for step in 1..=4 {
            let (model, loss, norm) =
                one_update(repeated, &mut repeated_optimizer, test_batch(&device, step))?;
            repeated = model;
            repeated_metrics.push((loss, norm));
        }
        for ((reference_loss, reference_norm), (repeat_loss, repeat_norm)) in
            reference_metrics.iter().zip(&repeated_metrics)
        {
            assert!((reference_loss - repeat_loss).abs() <= 1e-6);
            assert!((reference_norm - repeat_norm).abs() <= 1e-6);
        }
        assert_snapshots_close(&expected_parameters, &snapshot(&repeated), 1e-6);
        assert_eq!(
            expected_optimizer_tensors,
            repeated_optimizer.to_record().len()
        );
        let (uninterrupted, uninterrupted_loss, uninterrupted_norm) = one_update(
            uninterrupted,
            &mut uninterrupted_optimizer,
            test_batch(&device, 5),
        )?;
        let (repeated, repeated_loss, repeated_norm) =
            one_update(repeated, &mut repeated_optimizer, test_batch(&device, 5))?;
        assert!((uninterrupted_loss - repeated_loss).abs() <= 1e-6);
        assert!((uninterrupted_norm - repeated_norm).abs() <= 1e-6);
        let expected_probe_parameters = snapshot(&uninterrupted);
        assert_snapshots_close(&expected_probe_parameters, &snapshot(&repeated), 1e-6);

        let metadata = read_checkpoint_metadata(&checkpoint_root.join("checkpoint-000002"))?;
        assert_eq!(metadata.completed_updates, 2);
        assert_eq!(
            metadata.sampler_position,
            SamplerPosition {
                next_epoch: 0,
                next_batch_index: 2
            }
        );
        let mut resumed_run_config = run_config.clone();
        resumed_run_config.created_unix_seconds = 42;
        resumed_run_config.resumed_from = Some(
            checkpoint_root
                .join("checkpoint-000002")
                .display()
                .to_string(),
        );
        validate_resume_config(&metadata.run_config, &resumed_run_config, false)?;

        let fresh_device = Device::cuda(0).autodiff();
        fresh_device.seed(999);
        let resumed = OctonionTransformer::new(config.clone(), &fresh_device)?
            .try_load_file(checkpoint_root.join("checkpoint-000002/model.bpk"))?
            .train();
        let mut resumed = restore_parameter_ids(resumed, &metadata.parameter_ids)?;
        let mut resumed_optimizer = AdamWConfig::new()
            .with_weight_decay(0.1)
            .init()
            .load(checkpoint_root.join("checkpoint-000002/optimizer.bpk"))?;
        let mut resumed_metrics = Vec::new();
        for step in 3..=4 {
            let (model, loss, norm) = one_update(
                resumed,
                &mut resumed_optimizer,
                test_batch(&fresh_device, step),
            )?;
            resumed = model;
            resumed_metrics.push((loss, norm));
        }
        for ((reference_loss, reference_norm), (resumed_loss, resumed_norm)) in
            reference_metrics.iter().skip(2).zip(&resumed_metrics)
        {
            assert!((reference_loss - resumed_loss).abs() <= 1e-6);
            assert!((reference_norm - resumed_norm).abs() <= 1e-6);
        }
        assert_snapshots_close(&expected_parameters, &snapshot(&resumed), 1e-6);
        assert_eq!(
            expected_optimizer_tensors,
            resumed_optimizer.to_record().len()
        );
        let resumed_loss = final_loss(&resumed, test_batch(&fresh_device, 5))?;
        assert!((expected_loss - resumed_loss).abs() <= 1e-6);
        let (resumed, resumed_probe_loss, resumed_probe_norm) = one_update(
            resumed,
            &mut resumed_optimizer,
            test_batch(&fresh_device, 5),
        )?;
        assert!((uninterrupted_loss - resumed_probe_loss).abs() <= 1e-6);
        assert!((uninterrupted_norm - resumed_probe_norm).abs() <= 1e-6);
        assert_snapshots_close(&expected_probe_parameters, &snapshot(&resumed), 1e-6);

        fs::remove_dir_all(checkpoint_root)?;
        Ok(())
    }

    #[test]
    fn validation_uses_global_non_pad_target_mean_without_updates() -> AppResult<()> {
        let _guard = CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(119);
        let model = OctonionTransformer::new(small_config(), &device)?.train();
        let optimizer = AdamWConfig::new().with_weight_decay(0.1).init();
        let before_parameters = snapshot(&model);
        let before_optimizer = optimizer.into_bytes()?;
        let batches = vec![
            Tensor::from_data(TensorData::new(vec![1_i32, 2, 0, 0], [1, 4]), &device),
            Tensor::from_data(TensorData::new(vec![1_i32, 2, 3, 4], [1, 4]), &device),
        ];

        let validation_model = model.valid();
        let mut expected_sum = 0.0_f64;
        let mut expected_targets = 0_u64;
        let mut batch_means = Vec::new();
        for tokens in &batches {
            let count = valid_target_count(tokens.clone())?;
            let logits = validation_model.forward(tokens.clone())?;
            let loss =
                read_float_scalar(validation_model.next_token_loss(logits, tokens.clone())?)?;
            expected_sum += f64::from(loss) * count as f64;
            expected_targets += count;
            batch_means.push(f64::from(loss));
        }
        assert_eq!(expected_targets, 4);
        let expected_global_mean = expected_sum / expected_targets as f64;
        let actual = evaluate_batches(&model, batches)?;
        assert!((actual.0 - expected_global_mean).abs() <= 1e-6);
        assert_eq!(actual.1, expected_targets);
        assert_eq!(batch_means.len(), 2);
        assert_snapshots_close(&before_parameters, &snapshot(&model), 0.0);
        assert_eq!(before_optimizer, optimizer.into_bytes()?);
        Ok(())
    }
}
