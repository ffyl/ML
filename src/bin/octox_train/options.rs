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
    micro_batch_size: usize,
    allow_resume_smoke_update: bool,
    learning_rate: f64,
    warmup_steps: usize,
    min_lr_ratio: f64,
    grad_clip: f32,
    beta_2: f32,
    weight_decay: f64,
    exclude_weight_decay: bool,
    allow_resume_lr_change: bool,
    tie_weights: bool,
    gradient_checkpointing: bool,
    moe_enabled: bool,
    moe_experts: usize,
    moe_start_layer: usize,
    matrix_kernel: String,
    optimizer: String,
    lowrank_rank: usize,
    lowrank_cpu_offload: bool,
    d_model: usize,
    n_heads: usize,
    d_ff: usize,
    n_layers: usize,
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
    #[serde(default)]
    micro_batch_size: usize,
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
    #[serde(default)]
    tie_weights: bool,
    #[serde(default)]
    gradient_checkpointing: bool,
    #[serde(default)]
    moe_enabled: bool,
    #[serde(default = "default_moe_experts")]
    moe_experts: usize,
    #[serde(default)]
    moe_start_layer: usize,
    #[serde(default)]
    moe_aux_loss_coefficient: f32,
    resumed_from: Option<String>,
    #[serde(default)]
    precision: String,
    #[serde(default)]
    architecture: String,
    #[serde(default = "default_model_record_version")]
    model_record_version: u32,
    #[serde(default = "default_attention_kernel")]
    attention_kernel: String,
    #[serde(default = "default_lowrank_gemm_kernel")]
    lowrank_gemm_kernel: String,
    #[serde(default = "default_matrix_kernel")]
    matrix_kernel: String,
    #[serde(default = "default_lowrank_rank")]
    lowrank_rank: usize,
    #[serde(default)]
    lowrank_cpu_offload: bool,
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
    gradients: &'a GradientsParams,
    allowed_missing_parameter_ids: &'a HashSet<u64>,
    squared_norm: Option<Tensor<1>>,
    missing: usize,
}

impl ModuleVisitor for GradientNormVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let Some(gradient) = self.gradients.get::<D>(param.id) else {
            if !self.allowed_missing_parameter_ids.contains(&param.id.val()) {
                self.missing += 1;
            }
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
    gradients: &'a mut GradientsParams,
    scale: Tensor<1>,
}

impl ModuleVisitor for GradientScaleVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if let Some(gradient) = self.gradients.get::<D>(param.id) {
            // Reshape the one-element device scalar to a rank-D broadcast shape.
            let scale = self.scale.clone().reshape([1; D]);
            self.gradients
                .register::<D>(param.id, gradient.mul(scale));
        }
    }
}

/// Estimated retained activation bytes for one sample through one transformer layer.
/// Calibrated so the default 2 GiB micro-batch budget keeps an 8 GiB GPU from OOMing.
fn estimated_activation_bytes_per_layer_sample(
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

const MICRO_BATCH_ACTIVATION_BUDGET_BYTES: f64 = 2.0 * 1024.0 * 1024.0 * 1024.0;

fn resolve_micro_batch_size(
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
    let per_sample =
        estimated_activation_bytes_per_layer_sample(d_model, d_ff, n_heads, seq_len)
            * n_layers.max(1) as f64;
    if !(per_sample.is_finite() && per_sample > 0.0) {
        return 1;
    }
    (MICRO_BATCH_ACTIVATION_BUDGET_BYTES / per_sample)
        .floor()
        .clamp(1.0, batch_size as f64) as usize
}


fn default_moe_experts() -> usize { 4 }

fn default_model_record_version() -> u32 { 3 }
fn default_matrix_kernel() -> String { "lowrank".to_owned() }
fn default_lowrank_rank() -> usize { 64 }
