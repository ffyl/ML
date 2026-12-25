//! Command-line entry points for `octox sft ...`, `octox_sft`, and
//! `octox generate ...` (base-only, base+adapter, or release package).

use std::error::Error;
use std::fs::OpenOptions;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use burn::module::Module;
use burn::prelude::Device;

use crate::data::wiki::{BOS_ID, EOS_ID};
use crate::models::generation::{
    greedy_generate_with_adapter_and_options, load_adapter_for_checkpoint,
    load_inference_checkpoint,
};
use crate::models::stop_conditions::StopOptions;
use crate::models::release::load_release_package;

use super::dpo::{DPO_DEFAULT_VALIDATION_INTERVAL, DpoOptions, train_dpo};
use super::lora::{LoraConfig, TargetModule};
use super::merge::merge_adapter_checkpoint;
use super::prompt::{PromptFormat, code_mode_enabled, format_inference_prompt};
use super::trainer::{
    SFT_DEFAULT_VALIDATION_INTERVAL, SftOptions, load_sft_tokenizer, resolve_checkpoint_dir,
    train_sft,
};

type AppResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

/// Example JSONL record shared by CLI help and the TUI SFT training screen.
pub const SFT_EXAMPLE_JSONL: &str = r#"{"instruction":"Explain what LoRA is in one sentence.","output":"LoRA trains small low-rank adapter matrices while the base model stays frozen."}"#;

fn usage_sft() -> String {
    format!(
        "Usage:
  octox_sft --base-checkpoint DIR --tokenizer FILE --data FILE.jsonl --output DIR [options]
  octox_sft dpo --base-checkpoint DIR --tokenizer FILE --data PREF.jsonl --output DIR [options]
  octox_sft merge --base-checkpoint DIR --adapter DIR --output DIR

Training options:
  --validation-data FILE.jsonl   Optional validation JSONL
  --validation-interval N        Validate every N optimizer steps (default 1000;
                                 also runs at each epoch end and final step)
  --validation-batches N         Validation batches per check, 0 = full split (default 0)
  --resume ADAPTER_DIR           Resume from an adapter-NNNNNN checkpoint
  --max-steps N                  Optimizer steps when --epochs 0 (default 100)
  --epochs N                     Train for N full dataset epochs; >0 overrides --max-steps (default 0)
  --early-stop-patience N        Stop after N validations without best-loss improvement,
                                 0 = off (requires --validation-data; default 0)
  --batch-size N                 Examples per step (default 4)
  --micro-batch-size N           Examples per forward/backward, 0 = auto (default 0)
  --gradient-checkpointing       Recompute activations to save VRAM (default off)
  --no-gradient-checkpointing    Disable gradient checkpointing (default)
  --max-seq-len N                Max tokens <= model seq_len (default model seq_len)
  --learning-rate F              AdamW learning rate (default 0.0002)
  --weight-decay F               AdamW weight decay (default 0.0)
  --beta-2 F                     AdamW beta2 (default 0.999)
  --grad-clip F                  Global gradient norm clip (default 1.0)
  --seed U64                     Sampling/shuffle seed (default 42)
  --save-every N                 Checkpoint interval in steps (default 100)
  --log-every N                  Log interval in steps (default 10)
  --moe-aux-loss F               MoE router aux-loss coefficient (default 0.0)
  --lora-rank N                  LoRA rank (default 8)
  --lora-alpha F                 LoRA alpha (default 16.0)
  --lora-dropout F               LoRA dropout (default 0.05)
  --lora-targets LIST            q,k,v,o,ffn_expand,ffn_contract or aliases qkv,attention,ffn,all
  --lora-layers LIST             Layer indices/ranges e.g. 0,2-3 (default all layers)

Notes:
  - The base checkpoint is never modified; adapters use independent checkpoints.
  - CPU-offload paged SFT is not implemented; use standard Burn CUDA training.
  - LoRA merge supports LowRank base checkpoints only.
  - JSONL records contain instruction and output; optional input and context.
    Prompt format is Alpaca-style (### Context/Instruction/Input/Response).
  - The latest two adapter-NNNNNN checkpoints are kept; older ones are removed.

Example JSONL record:
  {SFT_EXAMPLE_JSONL}"
    )
}

fn parse_sft_options(args: Vec<String>) -> AppResult<Option<SftOptions>> {
    let mut base_checkpoint = None;
    let mut tokenizer = None;
    let mut data = None;
    let mut validation_data = None;
    let mut validation_interval = SFT_DEFAULT_VALIDATION_INTERVAL;
    let mut validation_batches = 0usize;
    let mut epochs = 0usize;
    let mut early_stop_patience = 0usize;
    let mut output = None;
    let mut resume = None;
    let mut max_steps = 100usize;
    let mut batch_size = 4usize;
    let mut micro_batch_size = 0usize;
    let mut gradient_checkpointing = false;
    let mut max_seq_len = 0usize;
    let mut learning_rate = 0.0002f64;
    let mut weight_decay = 0.0f32;
    let mut beta_2 = 0.999f32;
    let mut grad_clip = 1.0f32;
    let mut seed = 42u64;
    let mut save_every = 100usize;
    let mut log_every = 10usize;
    let mut moe_aux_loss_coefficient = 0.0f32;
    let mut lora = LoraConfig::default_config();
    let mut targets_override: Vec<String> = Vec::new();
    let mut layers_override: Option<String> = None;

    let mut iter = args.into_iter();
    while let Some(option) = iter.next() {
        if option == "--help" || option == "-h" {
            println!("{}", usage_sft());
            return Ok(None);
        }
        if option == "--lowrank-cpu-offload" {
            return Err(
                "CPU-offload paged SFT is not implemented; use the standard Burn CUDA SFT path"
                    .into(),
            );
        }
        if option == "--gradient-checkpointing" {
            gradient_checkpointing = true;
            continue;
        }
        if option == "--no-gradient-checkpointing" {
            gradient_checkpointing = false;
            continue;
        }
        let value = iter
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        let parse_usize = |v: &str| -> AppResult<usize> {
            v.parse::<usize>()
                .map_err(|_| format!("invalid integer for {option}: {v}").into())
        };
        match option.as_str() {
            "--base-checkpoint" => base_checkpoint = Some(PathBuf::from(value)),
            "--tokenizer" => tokenizer = Some(PathBuf::from(value)),
            "--data" => data = Some(PathBuf::from(value)),
            "--validation-data" => validation_data = Some(PathBuf::from(value)),
            "--validation-interval" => validation_interval = parse_usize(&value)?,
            "--validation-batches" => validation_batches = parse_usize(&value)?,
            "--output" => output = Some(PathBuf::from(value)),
            "--resume" => resume = Some(PathBuf::from(value)),
            "--max-steps" => max_steps = parse_usize(&value)?,
            "--epochs" => epochs = parse_usize(&value)?,
            "--early-stop-patience" => early_stop_patience = parse_usize(&value)?,
            "--batch-size" => batch_size = parse_usize(&value)?,
            "--micro-batch-size" => micro_batch_size = parse_usize(&value)?,
            "--max-seq-len" => max_seq_len = parse_usize(&value)?,
            "--learning-rate" | "--lr" => {
                learning_rate = value
                    .parse::<f64>()
                    .map_err(|_| format!("invalid learning rate: {value}"))?
            }
            "--weight-decay" => {
                weight_decay = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid weight decay: {value}"))?
            }
            "--beta-2" => {
                beta_2 = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid beta2: {value}"))?
            }
            "--grad-clip" => {
                grad_clip = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid grad clip: {value}"))?
            }
            "--seed" => {
                seed = value
                    .parse::<u64>()
                    .map_err(|_| format!("invalid seed: {value}"))?
            }
            "--save-every" => save_every = parse_usize(&value)?,
            "--log-every" => log_every = parse_usize(&value)?,
            "--moe-aux-loss" => {
                moe_aux_loss_coefficient = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid MoE aux loss coefficient: {value}"))?
            }
            "--lora-rank" => {
                lora.rank = parse_usize(&value)?;
            }
            "--lora-alpha" => {
                lora.alpha = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid LoRA alpha: {value}"))?
            }
            "--lora-dropout" => {
                lora.dropout = value
                    .parse::<f64>()
                    .map_err(|_| format!("invalid LoRA dropout: {value}"))?
            }
            "--lora-targets" => targets_override.push(value),
            "--lora-layers" => layers_override = Some(value),
            other => return Err(format!("unknown SFT option: {other}").into()),
        }
    }

    if !targets_override.is_empty() {
        lora.target_modules = LoraConfig::parse_targets(&targets_override)?;
    }
    if let Some(layers) = layers_override {
        if layers.trim() != "all" {
            lora.target_layers = Some(LoraConfig::parse_layers(&layers)?);
        }
    }

    if validation_interval == 0 {
        return Err("validation interval must be positive".into());
    }
    if epochs == 0 && max_steps == 0 {
        return Err("either --epochs or --max-steps must be positive".into());
    }
    if early_stop_patience > 0 && validation_data.is_none() {
        return Err("--early-stop-patience requires --validation-data".into());
    }
    if batch_size == 0 {
        return Err("batch size must be positive".into());
    }
    if micro_batch_size > batch_size {
        return Err(format!(
            "micro-batch size must be 0 (auto) or in 1..={batch_size}"
        )
        .into());
    }
    let base_checkpoint = base_checkpoint.ok_or("missing --base-checkpoint")?;
    let tokenizer = tokenizer.ok_or("missing --tokenizer")?;
    let data = data.ok_or("missing --data")?;
    let output = output.ok_or("missing --output")?;

    Ok(Some(SftOptions {
        base_checkpoint,
        tokenizer,
        data,
        validation_data,
        validation_interval,
        validation_batches,
        epochs,
        early_stop_patience,
        output,
        resume,
        max_steps,
        batch_size,
        micro_batch_size,
        gradient_checkpointing,
        max_seq_len,
        learning_rate,
        weight_decay,
        beta_2,
        grad_clip,
        seed,
        save_every,
        log_every,
        moe_aux_loss_coefficient,
        lora,
    }))
}

fn usage_dpo() -> String {
    r#"Usage:
  octox_sft dpo --base-checkpoint DIR --tokenizer FILE --data PREF.jsonl --output DIR [options]
  octox dpo --base-checkpoint DIR --tokenizer FILE --data PREF.jsonl --output DIR [options]

DPO options:
  --init-adapter ADAPTER_DIR     Start policy from an existing LoRA adapter (e.g. SFT+LoRA);
                                 it is also frozen as the DPO reference model
  --resume DPO_DIR               Resume from a dpo-NNNNNN checkpoint
  --max-steps N                  Optimizer steps when --epochs 0 (default 100)
  --epochs N                     Train for N full preference epochs; >0 overrides --max-steps (default 0)
  --validation-data PREF.jsonl   Optional preference JSONL for validation
  --validation-interval N        Validate every N optimizer steps (default 100;
                                 also runs at each epoch end and final step)
  --validation-batches N         Validation batches per check, 0 = full split (default 0)
  --early-stop-patience N        Stop after N validations without best-loss improvement,
                                 0 = off (requires --validation-data; default 0)
  --batch-size N                 Preference pairs per step (default 4)
  --max-seq-len N                Max tokens <= model seq_len (default model seq_len)
  --learning-rate F              AdamW learning rate (default 0.00005)
  --weight-decay F               AdamW weight decay (default 0.0)
  --beta-2 F                     AdamW beta2 (default 0.999)
  --grad-clip F                  Global gradient norm clip (default 1.0)
  --dpo-beta F                   DPO temperature beta (default 0.1)
  --seed U64                     Sampling/shuffle seed (default 42)
  --save-every N                 Checkpoint interval in steps (default 50)
  --log-every N                  Log interval in steps (default 1)
  --lora-rank N                  LoRA rank (default 8)
  --lora-alpha F                 LoRA alpha (default 16.0)
  --lora-dropout F               LoRA dropout (default 0.05)
  --lora-targets LIST            q,k,v,o,ffn_expand,ffn_contract or aliases
  --lora-layers LIST             Layer indices/ranges e.g. 0,2-3 (default all)

Preference JSONL record:
  {"prompt":"...","chosen":"...","rejected":"..."}

Notes:
  - Base checkpoint stays frozen; LoRA is the policy.
  - Without --init-adapter the reference is the bare base model. With
    --init-adapter the reference is a frozen copy of that initial adapter, so
    SFT+LoRA -> DPO starts with policy == reference (loss ln 2).
  - Loss is -log sigmoid(beta * ((policy_chosen - policy_rejected)
    - (ref_chosen - ref_rejected))) over masked response-token log-probs.
  - Latest two dpo-NNNNNN checkpoints under OUTPUT/dpo are kept."#
        .to_owned()
}

fn parse_dpo_options(args: Vec<String>) -> AppResult<Option<DpoOptions>> {
    let mut base_checkpoint = None;
    let mut tokenizer = None;
    let mut data = None;
    let mut validation_data = None;
    let mut validation_interval = DPO_DEFAULT_VALIDATION_INTERVAL;
    let mut validation_batches = 0usize;
    let mut epochs = 0usize;
    let mut early_stop_patience = 0usize;
    let mut output = None;
    let mut resume = None;
    let mut init_adapter = None;
    let mut max_steps = 100usize;
    let mut batch_size = 4usize;
    let mut max_seq_len = 0usize;
    let mut learning_rate = 0.00005f64;
    let mut weight_decay = 0.0f32;
    let mut beta_2 = 0.999f32;
    let mut grad_clip = 1.0f32;
    let mut seed = 42u64;
    let mut save_every = 50usize;
    let mut log_every = 1usize;
    let mut dpo_beta = 0.1f32;
    let mut lora = LoraConfig::default_config();
    let mut targets_override: Vec<String> = Vec::new();
    let mut layers_override: Option<String> = None;

    let mut iter = args.into_iter();
    while let Some(option) = iter.next() {
        if option == "--help" || option == "-h" {
            println!("{}", usage_dpo());
            return Ok(None);
        }
        if option == "--lowrank-cpu-offload" {
            return Err(
                "CPU-offload paged DPO is not implemented; use standard Burn CUDA DPO".into(),
            );
        }
        let value = iter
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        let parse_usize = |v: &str| -> AppResult<usize> {
            v.parse::<usize>()
                .map_err(|_| format!("invalid integer for {option}: {v}").into())
        };
        match option.as_str() {
            "--base-checkpoint" => base_checkpoint = Some(PathBuf::from(value)),
            "--tokenizer" => tokenizer = Some(PathBuf::from(value)),
            "--data" => data = Some(PathBuf::from(value)),
            "--validation-data" => validation_data = Some(PathBuf::from(value)),
            "--validation-interval" => validation_interval = parse_usize(&value)?,
            "--validation-batches" => validation_batches = parse_usize(&value)?,
            "--output" => output = Some(PathBuf::from(value)),
            "--resume" => resume = Some(PathBuf::from(value)),
            "--init-adapter" => init_adapter = Some(PathBuf::from(value)),
            "--max-steps" => max_steps = parse_usize(&value)?,
            "--epochs" => epochs = parse_usize(&value)?,
            "--early-stop-patience" => early_stop_patience = parse_usize(&value)?,
            "--batch-size" => batch_size = parse_usize(&value)?,
            "--max-seq-len" => max_seq_len = parse_usize(&value)?,
            "--learning-rate" | "--lr" => {
                learning_rate = value
                    .parse::<f64>()
                    .map_err(|_| format!("invalid learning rate: {value}"))?
            }
            "--weight-decay" => {
                weight_decay = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid weight decay: {value}"))?
            }
            "--beta-2" => {
                beta_2 = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid beta2: {value}"))?
            }
            "--grad-clip" => {
                grad_clip = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid grad clip: {value}"))?
            }
            "--dpo-beta" => {
                dpo_beta = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid dpo beta: {value}"))?
            }
            "--seed" => {
                seed = value
                    .parse::<u64>()
                    .map_err(|_| format!("invalid seed: {value}"))?
            }
            "--save-every" => save_every = parse_usize(&value)?,
            "--log-every" => log_every = parse_usize(&value)?,
            "--lora-rank" => lora.rank = parse_usize(&value)?,
            "--lora-alpha" => {
                lora.alpha = value
                    .parse::<f32>()
                    .map_err(|_| format!("invalid LoRA alpha: {value}"))?
            }
            "--lora-dropout" => {
                lora.dropout = value
                    .parse::<f64>()
                    .map_err(|_| format!("invalid LoRA dropout: {value}"))?
            }
            "--lora-targets" => targets_override.push(value),
            "--lora-layers" => layers_override = Some(value),
            other => return Err(format!("unknown DPO option: {other}").into()),
        }
    }
    if !targets_override.is_empty() {
        lora.target_modules = LoraConfig::parse_targets(&targets_override)?;
    }
    if let Some(layers) = layers_override {
        if layers.trim() != "all" {
            lora.target_layers = Some(LoraConfig::parse_layers(&layers)?);
        }
    }
    if validation_interval == 0 {
        return Err("validation interval must be positive".into());
    }
    if epochs == 0 && max_steps == 0 {
        return Err("either --epochs or --max-steps must be positive".into());
    }
    if early_stop_patience > 0 && validation_data.is_none() {
        return Err("--early-stop-patience requires --validation-data".into());
    }
    if batch_size == 0 {
        return Err("batch size must be positive".into());
    }
    let base_checkpoint = base_checkpoint.ok_or("missing --base-checkpoint")?;
    let tokenizer = tokenizer.ok_or("missing --tokenizer")?;
    let data = data.ok_or("missing --data")?;
    let output = output.ok_or("missing --output")?;
    Ok(Some(DpoOptions {
        base_checkpoint,
        tokenizer,
        data,
        validation_data,
        validation_interval,
        validation_batches,
        early_stop_patience,
        output,
        resume,
        init_adapter,
        epochs,
        max_steps,
        batch_size,
        max_seq_len,
        learning_rate,
        weight_decay,
        beta_2,
        grad_clip,
        seed,
        save_every,
        log_every,
        dpo_beta,
        lora,
    }))
}

fn run_dpo(args: Vec<String>) -> AppResult<()> {
    let Some(options) = parse_dpo_options(args)? else {
        return Ok(());
    };
    let summary = train_dpo(options)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

/// Entry point for `octox dpo ...` and `octox_sft dpo ...`.
pub fn run_dpo_args(args: Vec<String>) -> AppResult<()> {
    run_dpo(args)
}

fn run_merge(args: Vec<String>) -> AppResult<()> {
    let mut base_checkpoint = None;
    let mut adapter = None;
    let mut output = None;
    let mut iter = args.into_iter();
    while let Some(option) = iter.next() {
        if option == "--help" || option == "-h" {
            println!("Usage: octox_sft merge --base-checkpoint DIR --adapter DIR --output DIR");
            return Ok(());
        }
        let value = iter
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        match option.as_str() {
            "--base-checkpoint" => base_checkpoint = Some(PathBuf::from(value)),
            "--adapter" => adapter = Some(PathBuf::from(value)),
            "--output" => output = Some(PathBuf::from(value)),
            other => return Err(format!("unknown merge option: {other}").into()),
        }
    }
    let base_checkpoint = base_checkpoint.ok_or("missing --base-checkpoint")?;
    let adapter = adapter.ok_or("missing --adapter")?;
    let output = output.ok_or("missing --output")?;
    let device = Device::cuda(0);
    let base_dir = resolve_checkpoint_dir(&base_checkpoint)?;
    let merged = merge_adapter_checkpoint(&base_dir, &adapter, &output, &device)?;
    let report = serde_json::json!({
        "merged_checkpoint": merged.checkpoint_dir.display().to_string(),
        "checkpoint_step": merged.checkpoint_step,
        "model_sha256": merged.model_sha256,
        "lowrank_rank": merged.run.lowrank_rank,
        "matrix_kernel": merged.run.matrix_kernel,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Entry point for `octox_sft` and `octox sft ...`.
pub fn run_sft_args(args: Vec<String>) -> AppResult<()> {
    if args.first().map(String::as_str) == Some("merge") {
        return run_merge(args.into_iter().skip(1).collect());
    }
    if args.first().map(String::as_str) == Some("dpo") {
        return run_dpo(args.into_iter().skip(1).collect());
    }
    let Some(options) = parse_sft_options(args)? else {
        return Ok(());
    };
    let summary = train_sft(options)?;
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

#[derive(Debug)]
struct GenerateOptions {
    package: Option<PathBuf>,
    checkpoint: Option<PathBuf>,
    tokenizer: Option<PathBuf>,
    adapter: Option<PathBuf>,
    prompts: Vec<String>,
    max_new_tokens: usize,
    prompt_format: Option<PromptFormat>,
    output: Option<PathBuf>,
}

fn parse_generate_options(args: Vec<String>) -> AppResult<Option<GenerateOptions>> {
    let mut options = GenerateOptions {
        package: None,
        checkpoint: None,
        tokenizer: None,
        adapter: None,
        prompts: Vec::new(),
        max_new_tokens: 192,
        prompt_format: None,
        output: None,
    };
    let mut iter = args.into_iter();
    while let Some(option) = iter.next() {
        if option == "--help" || option == "-h" {
            println!(
                "Usage:
  octox_generate --package DIR [--prompt TEXT] [--max-new-tokens N (default 192)] [--output JSON]
  octox_generate --checkpoint DIR [--tokenizer FILE] [--adapter DIR]
                 [--prompt TEXT] [--max-new-tokens N (default 192)] [--prompt-format FORMAT]
                 [--output JSON]

Prompt formats:
  auto          Wrap raw prompts as Alpaca instructions, or as code continuation
                for code snippets (default with --adapter)
  raw           Send prompt text unchanged (default without --adapter)
  instruction   Wrap raw text as ### Instruction / ### Response
  code          Wrap raw text as \"Continue the following code naturally.\" input
  text          Wrap raw text as \"Continue the following text naturally.\" input
Prompts already starting with ### Context/Instruction/Input/Response headers
are never wrapped twice."
            );
            return Ok(None);
        }
        let value = iter
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        match option.as_str() {
            "--package" => options.package = Some(PathBuf::from(value)),
            "--checkpoint" | "--checkpoint-dir" => options.checkpoint = Some(PathBuf::from(value)),
            "--tokenizer" => options.tokenizer = Some(PathBuf::from(value)),
            "--adapter" => options.adapter = Some(PathBuf::from(value)),
            "--prompt" => options.prompts.push(value),
            "--max-new-tokens" => {
                options.max_new_tokens = value
                    .parse()
                    .map_err(|_| format!("invalid max new tokens: {value}"))?
            }
            "--prompt-format" => options.prompt_format = Some(PromptFormat::parse(&value)?),
            "--output" => options.output = Some(PathBuf::from(value)),
            other => return Err(format!("unknown generate option: {other}").into()),
        }
    }
    if options.max_new_tokens == 0 {
        return Err("max_new_tokens must be positive".into());
    }
    if options.prompts.is_empty() {
        options
            .prompts
            .push("The history of the Roman Empire".to_owned());
    }
    if options.package.is_some() && (options.checkpoint.is_some() || options.adapter.is_some()) {
        return Err("use either --package or --checkpoint/--adapter, not both".into());
    }
    if options.package.is_none() && options.checkpoint.is_none() {
        return Err("missing --package or --checkpoint".into());
    }
    Ok(Some(options))
}

fn resolve_tokenizer_path(checkpoint_dir: &Path, explicit: Option<&Path>) -> AppResult<PathBuf> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    let mut candidates = Vec::new();
    candidates.push(checkpoint_dir.join("tokenizer.json"));
    if let Some(run_dir) = checkpoint_dir.parent() {
        candidates.push(run_dir.join("tokenizer.json"));
        candidates.push(run_dir.join("processed").join("tokenizer.json"));
        candidates.push(run_dir.join("tokenizer").join("tokenizer.json"));
    }
    for candidate in &candidates {
        if candidate.is_file() {
            return Ok(candidate.clone());
        }
    }
    Err(format!(
        "missing --tokenizer; looked in {}",
        candidates
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    )
    .into())
}

fn effective_prompt_format(explicit: Option<PromptFormat>, has_adapter: bool) -> PromptFormat {
    explicit.unwrap_or(if has_adapter {
        PromptFormat::Auto
    } else {
        PromptFormat::Raw
    })
}

fn run_generate(args: Vec<String>) -> AppResult<()> {
    let Some(options) = parse_generate_options(args)? else {
        return Ok(());
    };
    let device = Device::cuda(0);
    let mut samples = Vec::with_capacity(options.prompts.len());
    let report;
    if let Some(package) = options.package.as_ref() {
        let release = load_release_package(package, &device)?;
        let format = effective_prompt_format(options.prompt_format, false);
        for prompt in &options.prompts {
            let (model_prompt, template) = format_inference_prompt(prompt, format);
            let code_mode = code_mode_enabled(prompt, &model_prompt, template);
            let generation = greedy_generate_with_adapter_and_options(
                &release.model,
                None,
                &release.tokenizer,
                &model_prompt,
                options.max_new_tokens,
                release.manifest.run.sequence_length,
                release.manifest.pad_token_id,
                release.manifest.bos_token_id,
                release.manifest.eos_token_id,
                &device,
                StopOptions { code_mode },
            )?;
            samples.push(serde_json::json!({
                "prompt": prompt,
                "formatted_prompt": model_prompt,
                "prompt_template": template.as_str(),
                "generated_text": generation.text,
                "generated_token_ids": generation.token_ids,
                "stopped_on_eos": generation.stopped_on_eos,
                "stop_reason": generation.stop_reason.as_str(),
            }));
        }
        report = serde_json::json!({
            "artifact_dir": release.artifact_dir,
            "artifact_format_version": release.manifest.format_version,
            "checkpoint_identity": release.manifest.checkpoint_identity,
            "checkpoint_step": release.manifest.checkpoint_step,
            "model_sha256": release.manifest.model_sha256,
            "tokenizer_sha256": release.manifest.tokenizer_sha256,
            "mode": "release_package",
            "decoding": {
                "strategy": "greedy",
                "max_new_tokens": options.max_new_tokens,
                "prompt_format": format.as_str(),
                "pad_token_id": release.manifest.pad_token_id,
                "bos_token_id": release.manifest.bos_token_id,
                "eos_token_id": release.manifest.eos_token_id,
                "stop_conditions": ["eos", "whitespace", "repeat", "brace_close", "max_tokens"],
                "autodiff": false
            },
            "samples": samples,
        });
    } else {
        let checkpoint_path = options.checkpoint.as_ref().expect("checkpoint required");
        let checkpoint_dir = resolve_checkpoint_dir(checkpoint_path)?;
        let checkpoint = load_inference_checkpoint(&checkpoint_dir, &device)?;
        let tokenizer_path = resolve_tokenizer_path(&checkpoint_dir, options.tokenizer.as_deref())?;
        let (tokenizer, tokenizer_sha256) = load_sft_tokenizer(&tokenizer_path, &checkpoint.run)?;
        let mut adapter_identity = None;
        let loaded_adapter = if let Some(adapter_dir) = options.adapter.as_deref() {
            let (adapter, metadata) =
                load_adapter_for_checkpoint(&checkpoint, adapter_dir, &device)?;
            adapter_identity = Some(serde_json::json!({
                "adapter_dir": adapter_dir.display().to_string(),
                "adapters_parameters": metadata.parameter_count,
                "base_model_sha256": metadata.base_model_sha256,
                "lora": metadata.lora,
            }));
            Some(adapter.valid())
        } else {
            None
        };
        let format = effective_prompt_format(options.prompt_format, loaded_adapter.is_some());
        for prompt in &options.prompts {
            let (model_prompt, template) = format_inference_prompt(prompt, format);
            let code_mode = code_mode_enabled(prompt, &model_prompt, template);
            let generation = greedy_generate_with_adapter_and_options(
                &checkpoint.model,
                loaded_adapter.as_ref(),
                &tokenizer,
                &model_prompt,
                options.max_new_tokens,
                checkpoint.run.sequence_length,
                checkpoint.run.pad_token_id,
                BOS_ID,
                EOS_ID,
                &device,
                StopOptions { code_mode },
            )?;
            samples.push(serde_json::json!({
                "prompt": prompt,
                "formatted_prompt": model_prompt,
                "prompt_template": template.as_str(),
                "generated_text": generation.text,
                "generated_token_ids": generation.token_ids,
                "stopped_on_eos": generation.stopped_on_eos,
                "stop_reason": generation.stop_reason.as_str(),
            }));
        }
        report = serde_json::json!({
            "checkpoint_identity": checkpoint.checkpoint_identity,
            "checkpoint_step": checkpoint.checkpoint_step,
            "checkpoint_dir": checkpoint_dir.display().to_string(),
            "model_sha256": checkpoint.model_sha256,
            "tokenizer_sha256": tokenizer_sha256,
            "mode": if adapter_identity.is_some() { "base_plus_adapter" } else { "base_only" },
            "adapter": adapter_identity,
            "decoding": {
                "strategy": "greedy",
                "max_new_tokens": options.max_new_tokens,
                "prompt_format": format.as_str(),
                "pad_token_id": checkpoint.run.pad_token_id,
                "bos_token_id": BOS_ID,
                "eos_token_id": EOS_ID,
                "stop_conditions": ["eos", "whitespace", "repeat", "brace_close", "max_tokens"],
                "autodiff": false
            },
            "samples": samples,
        });
    }
    if let Some(output) = options.output {
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output)?;
        serde_json::to_writer_pretty(BufWriter::new(file), &report)?;
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

/// Entry point for `octox generate ...` and `octox_generate ...`.
pub fn run_generate_args(args: Vec<String>) -> AppResult<()> {
    run_generate(args)
}

/// Parses LoRA targets for external callers/tests.
pub fn parse_lora_targets(raw: &[String]) -> Result<Vec<TargetModule>, String> {
    LoraConfig::parse_targets(raw)
}

#[cfg(test)]
mod generate_cli_tests {
    use super::{effective_prompt_format, parse_generate_options};
    use crate::sft::prompt::PromptFormat;

    fn args() -> Vec<String> {
        vec![
            "--checkpoint".into(),
            "base".into(),
            "--prompt".into(),
            "who is json?".into(),
        ]
    }

    #[test]
    fn generate_parses_prompt_format_and_defaults_by_adapter_mode() {
        let options = parse_generate_options(args()).unwrap().unwrap();
        assert_eq!(options.max_new_tokens, 192);
        assert_eq!(options.prompt_format, None);
        assert_eq!(
            effective_prompt_format(options.prompt_format, false),
            PromptFormat::Raw
        );
        assert_eq!(
            effective_prompt_format(options.prompt_format, true),
            PromptFormat::Auto
        );

        let mut formatted = args();
        formatted.extend(["--adapter".into(), "adapter".into()]);
        formatted.extend(["--prompt-format".into(), "code".into()]);
        let options = parse_generate_options(formatted).unwrap().unwrap();
        assert_eq!(options.prompt_format, Some(PromptFormat::CodeContinuation));
        assert_eq!(
            effective_prompt_format(options.prompt_format, true),
            PromptFormat::CodeContinuation
        );

        let mut invalid = args();
        invalid.extend(["--prompt-format".into(), "bogus".into()]);
        let error = parse_generate_options(invalid).unwrap_err().to_string();
        assert!(error.contains("invalid prompt format"), "{error}");
    }
}

#[cfg(test)]
mod sft_cli_tests {
    use super::parse_sft_options;

    fn args() -> Vec<String> {
        vec![
            "--base-checkpoint".into(),
            "base".into(),
            "--tokenizer".into(),
            "tokenizer.json".into(),
            "--data".into(),
            "train.jsonl".into(),
            "--output".into(),
            "out".into(),
        ]
    }

    #[test]
    fn parses_micro_batch_and_checkpointing_flags() {
        let options = parse_sft_options(args()).unwrap().unwrap();
        assert_eq!(options.micro_batch_size, 0);
        assert!(!options.gradient_checkpointing);

        let mut overrides = args();
        overrides.extend([
            "--batch-size".into(),
            "8".into(),
            "--micro-batch-size".into(),
            "2".into(),
            "--gradient-checkpointing".into(),
            "--max-steps".into(),
            "3".into(),
        ]);
        let options = parse_sft_options(overrides).unwrap().unwrap();
        assert_eq!(options.batch_size, 8);
        assert_eq!(options.micro_batch_size, 2);
        assert!(options.gradient_checkpointing);
        assert_eq!(options.max_steps, 3);

        let mut disabled = args();
        disabled.extend([
            "--gradient-checkpointing".into(),
            "--no-gradient-checkpointing".into(),
        ]);
        let options = parse_sft_options(disabled).unwrap().unwrap();
        assert!(!options.gradient_checkpointing);

        let mut oversized = args();
        oversized.extend([
            "--batch-size".into(),
            "4".into(),
            "--micro-batch-size".into(),
            "5".into(),
        ]);
        let error = parse_sft_options(oversized).unwrap_err().to_string();
        assert!(error.contains("micro-batch size"), "{error}");
    }
}

#[cfg(test)]
mod dpo_cli_tests {
    use super::parse_dpo_options;
    use std::path::PathBuf;

    fn args() -> Vec<String> {
        vec![
            "--base-checkpoint".into(),
            "base".into(),
            "--tokenizer".into(),
            "tokenizer.json".into(),
            "--data".into(),
            "preferences.jsonl".into(),
            "--output".into(),
            "out".into(),
        ]
    }

    #[test]
    fn parses_dpo_options_with_defaults_and_overrides() {
        let options = parse_dpo_options(args()).unwrap().unwrap();
        assert_eq!(options.base_checkpoint, PathBuf::from("base"));
        assert_eq!(options.max_steps, 100);
        assert_eq!(options.batch_size, 4);
        assert_eq!(options.learning_rate, 0.00005);
        assert_eq!(options.save_every, 50);
        assert_eq!(options.dpo_beta, 0.1);
        assert_eq!(options.lora.rank, 8);
        assert!(options.init_adapter.is_none());

        let mut overrides = args();
        overrides.extend([
            "--max-steps".into(),
            "7".into(),
            "--batch-size".into(),
            "2".into(),
            "--learning-rate".into(),
            "0.001".into(),
            "--dpo-beta".into(),
            "0.25".into(),
            "--save-every".into(),
            "3".into(),
            "--lora-rank".into(),
            "4".into(),
            "--lora-targets".into(),
            "q,k".into(),
            "--lora-layers".into(),
            "0".into(),
            "--init-adapter".into(),
            "target/sft/adapters/adapter-000010".into(),
        ]);
        let options = parse_dpo_options(overrides).unwrap().unwrap();
        assert_eq!(
            options.init_adapter,
            Some(PathBuf::from("target/sft/adapters/adapter-000010"))
        );
        assert_eq!(options.max_steps, 7);
        assert_eq!(options.batch_size, 2);
        assert_eq!(options.learning_rate, 0.001);
        assert_eq!(options.dpo_beta, 0.25);
        assert_eq!(options.save_every, 3);
        assert_eq!(options.lora.rank, 4);
        assert_eq!(options.lora.target_modules.len(), 2);
        assert_eq!(options.lora.target_layers, Some(vec![0]));
    }

    #[test]
    fn dpo_cli_rejects_missing_required_and_cpu_offload() {
        let mut missing = args();
        missing.truncate(2);
        let error = parse_dpo_options(missing).unwrap_err().to_string();
        assert!(error.contains("--tokenizer"), "{error}");

        let mut unknown = args();
        unknown.extend(["--unknown".into(), "1".into()]);
        assert!(parse_dpo_options(unknown).is_err());

        let mut offload = args();
        offload.push("--lowrank-cpu-offload".into());
        let error = parse_dpo_options(offload).unwrap_err().to_string();
        assert!(error.contains("CPU-offload"), "{error}");
    }
}
