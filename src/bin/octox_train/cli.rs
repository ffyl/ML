fn usage() -> &'static str {
    "usage: octox [--data-dir PATH] [--output-dir PATH] \
     [--stage LABEL] \
     [--resume-from CHECKPOINT_DIR] [--updates 1..=5000 | --epochs 1..=100] \
     [--validation-interval POSITIVE_INTEGER] [--validation-batches N (0=full)] \
     [--batch-size 1..=64] [--micro-batch-size N (0=auto, 1..=batch-size)] [--lr VALUE] [--warmup-steps N] [--min-lr-ratio 0..=1] \
     [--grad-clip VALUE] [--beta2 VALUE] [--weight-decay VALUE] [--seed U64] \
     [--no-weight-decay-exclusions] [--tie-weights | --untie-weights] [--gradient-checkpointing balanced] [--moe] [--moe-experts 2..=16] [--moe-start-layer N] [--matrix-kernel lowrank] [--optimizer adamw|muon] [--lowrank-rank N] [--d-model N] [--n-heads N] [--d-ff N] [--n-layers N] [--lowrank-cpu-offload] [--allow-resume-lr-change] [--allow-resume-smoke-update]"
}

#[allow(dead_code)]
fn parse_options() -> AppResult<Options> {
    parse_options_from(std::env::args().skip(1))
}

fn parse_options_from<I>(mut args: I) -> AppResult<Options>
where
    I: Iterator<Item = String>,
{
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
        micro_batch_size: 0,
        allow_resume_smoke_update: false,
        learning_rate: DEFAULT_LEARNING_RATE,
        warmup_steps: DEFAULT_WARMUP_STEPS,
        min_lr_ratio: DEFAULT_MIN_LR_RATIO,
        grad_clip: DEFAULT_GRAD_CLIP,
        beta_2: DEFAULT_BETA_2,
        weight_decay: DEFAULT_WEIGHT_DECAY,
        exclude_weight_decay: true,
        allow_resume_lr_change: false,
        tie_weights: true,
        gradient_checkpointing: false,
        moe_enabled: false,
        moe_experts: 4,
        moe_start_layer: 2,
        matrix_kernel: "lowrank".to_owned(),
        optimizer: "adamw".to_owned(),
        lowrank_rank: 64,
        lowrank_cpu_offload: false,
        d_model: D_MODEL,
        n_heads: HEADS,
        d_ff: D_FF,
        n_layers: LAYERS,
        seed: DEFAULT_SEED,
    };
    let mut updates_were_set = false;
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
        if argument == "--moe" {
            options.moe_enabled = true;
            continue;
        }
        if argument == "--tie-weights" {
            options.tie_weights = true;
            continue;
        }
        if argument == "--untie-weights" {
            options.tie_weights = false;
            continue;
        }
        if argument == "--lowrank-cpu-offload" {
            options.lowrank_cpu_offload = true;
            continue;
        }
        if argument == "--gradient-checkpointing" {
            let strategy = args.next().ok_or_else(|| format!("missing value for --gradient-checkpointing\n{}", usage()))?;
            if strategy != "balanced" {
                return Err("--gradient-checkpointing currently supports only: balanced".into());
            }
            options.gradient_checkpointing = true;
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
            "--micro-batch-size" => options.micro_batch_size = value.parse()?,
            "--lr" => options.learning_rate = value.parse()?,
            "--warmup-steps" => options.warmup_steps = value.parse()?,
            "--min-lr-ratio" => options.min_lr_ratio = value.parse()?,
            "--grad-clip" => options.grad_clip = value.parse()?,
            "--beta2" => options.beta_2 = value.parse()?,
            "--weight-decay" => options.weight_decay = value.parse()?,
            "--seed" => options.seed = value.parse()?,
            "--moe-experts" => options.moe_experts = value.parse()?,
            "--moe-start-layer" => options.moe_start_layer = value.parse()?,
            "--matrix-kernel" => options.matrix_kernel = value,
            "--optimizer" => options.optimizer = value,
            "--lowrank-rank" => options.lowrank_rank = value.parse()?,
            "--d-model" => options.d_model = value.parse()?,
            "--n-heads" => options.n_heads = value.parse()?,
            "--d-ff" => options.d_ff = value.parse()?,
            "--n-layers" => options.n_layers = value.parse()?,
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
    if options.matrix_kernel != "lowrank" {
        return Err("only the lowrank matrix kernel is supported".into());
    }
    if options.optimizer != "adamw" && options.optimizer != "muon" {
        return Err("optimizer must be adamw or muon".into());
    }
    if options.d_model == 0 || options.d_ff == 0 || options.n_heads == 0 || options.n_layers == 0 {
        return Err("d_model, d_ff, n_heads, and n_layers must be positive".into());
    }
    if options.lowrank_rank == 0 || options.lowrank_rank > options.d_model.min(options.d_ff) {
        return Err("LowRank rank must be in 1..=min(d_model, d_ff)".into());
    }
    if options.lowrank_cpu_offload && options.optimizer == "muon" {
        return Err("--lowrank-cpu-offload currently supports only --optimizer adamw (CpuAdamW)".into());
    }
    if options.moe_enabled && !(2..=16).contains(&options.moe_experts) {
        return Err("MoE expert count must be in 2..=16".into());
    }
    if options.validation_interval == 0 {
        return Err("validation interval must be positive".into());
    }
    if options.batch_size == 0 || options.batch_size > MAX_BATCH_SIZE {
        return Err(format!("batch size must be in 1..={MAX_BATCH_SIZE}").into());
    }
    if options.micro_batch_size > options.batch_size {
        return Err(format!(
            "micro-batch size must be 0 (auto) or in 1..={}",
            options.batch_size
        )
        .into());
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


#[cfg(test)]
mod moe_cli_tests {
    use super::{parse_options_from, resolve_micro_batch_size};

    #[test]
    fn parses_sparse_moe_settings() {
        let options = parse_options_from([
            "--updates", "1", "--moe", "--moe-experts", "4", "--moe-start-layer", "2",
        ].into_iter().map(str::to_owned)).unwrap();
        assert!(options.moe_enabled);
        assert_eq!(options.moe_experts, 4);
        assert_eq!(options.moe_start_layer, 2);
    }

    #[test]
    fn parses_lowrank_matrix_kernel() {
        let options = parse_options_from([
            "--updates", "1", "--matrix-kernel", "lowrank",
        ].into_iter().map(str::to_owned)).unwrap();
        assert_eq!(options.matrix_kernel, "lowrank");
        assert_eq!(options.lowrank_rank, 64);
    }

    #[test]
    fn rejects_unknown_matrix_kernel() {
        let result = parse_options_from([
            "--updates", "1", "--matrix-kernel", "dense",
        ].into_iter().map(str::to_owned));
        assert!(result.is_err());
    }

    #[test]
    fn rejects_invalid_moe_expert_count() {
        let result = parse_options_from([
            "--updates", "1", "--moe", "--moe-experts", "1",
        ].into_iter().map(str::to_owned));
        assert!(result.is_err());
    }

    #[test]
    fn parses_lowrank_cpu_offload_flag() {
        let options = parse_options_from([
            "--updates", "1", "--matrix-kernel", "lowrank", "--lowrank-cpu-offload",
        ].into_iter().map(str::to_owned)).unwrap();
        assert!(options.lowrank_cpu_offload);
        assert_eq!(options.matrix_kernel, "lowrank");
    }

    #[test]
    fn rejects_lowrank_cpu_offload_with_incompatible_options() {
        let with_octonion = parse_options_from([
            "--updates", "1", "--matrix-kernel", "octonion", "--lowrank-cpu-offload",
        ].into_iter().map(str::to_owned));
        assert!(with_octonion.is_err());

        let with_muon = parse_options_from([
            "--updates", "1", "--matrix-kernel", "lowrank", "--optimizer", "muon", "--lowrank-cpu-offload",
        ].into_iter().map(str::to_owned));
        assert!(with_muon.is_err());

        let with_moe = parse_options_from([
            "--updates", "1", "--matrix-kernel", "lowrank", "--lowrank-cpu-offload", "--moe",
        ].into_iter().map(str::to_owned));
        let with_moe = with_moe.expect("demand-paged LowRank MoE should be accepted");
        assert!(with_moe.lowrank_cpu_offload);
        assert!(with_moe.moe_enabled);
    }

    #[test]
    fn parses_and_validates_micro_batch_size() {
        let options = parse_options_from([
            "--updates", "1", "--batch-size", "8", "--micro-batch-size", "2",
        ].into_iter().map(str::to_owned)).unwrap();
        assert_eq!(options.micro_batch_size, 2);
        let oversized = parse_options_from([
            "--updates", "1", "--batch-size", "8", "--micro-batch-size", "9",
        ].into_iter().map(str::to_owned));
        assert!(oversized.is_err());
    }

    #[test]
    fn auto_micro_batch_size_bounds_activation_memory() {
        assert_eq!(
            resolve_micro_batch_size(0, 8, 8, 2048, 8192, 32, 512),
            2
        );
        assert_eq!(
            resolve_micro_batch_size(0, 8, 4, 2048, 8192, 32, 512),
            4
        );
        assert_eq!(
            resolve_micro_batch_size(0, 4, 1, 16, 64, 2, 8),
            4
        );
        assert_eq!(
            resolve_micro_batch_size(3, 8, 8, 2048, 8192, 32, 512),
            3
        );
    }

    #[test]
    fn parses_muon_optimizer() {
        let options = parse_options_from([
            "--updates", "1", "--optimizer", "muon",
        ].into_iter().map(str::to_owned)).unwrap();
        assert_eq!(options.optimizer, "muon");
        let bad = parse_options_from([
            "--updates", "1", "--optimizer", "soap",
        ].into_iter().map(str::to_owned));
        assert!(bad.is_err());
    }
}
