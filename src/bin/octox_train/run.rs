fn run() -> AppResult<()> {
    run_with_args(std::env::args().skip(1).collect())
}

pub(crate) fn run_with_args(args: Vec<String>) -> AppResult<()> {
    let mut active_run = None;
    let result = run_inner(&mut active_run, args);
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

fn run_inner(active_run: &mut Option<ActiveRun>, args: Vec<String>) -> AppResult<()> {
    let mut options = parse_options_from(args.into_iter())?;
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
        && octonion_forward_kernel != "dense_bf16"
        && !(cfg!(feature = "cublas-gemm")
            && (octonion_forward_kernel == "dense_fp16_cublas"
                || octonion_forward_kernel == "dense_bf16_cublas"))
    {
        return Err(
            "OCTOX_OCTONION_FORWARD_KERNEL must be baseline, tiled, dense_fp16, dense_bf16, or a cublas variant when cublas-gemm is enabled"
                .into(),
        );
    }
    let octonion_dw_kernel = match std::env::var("OCTOX_OCTONION_DW_KERNEL") {
        Ok(v) => v,
        Err(_) => {
            let v = if octonion_forward_kernel.contains("bf16") {
                "dense_bf16".to_owned()
            } else {
                default_octonion_dw_kernel()
            };
            println!("INFO: OCTOX_OCTONION_DW_KERNEL not set, defaulting to {v}");
            v
        }
    };
    if octonion_dw_kernel != "baseline"
        && octonion_dw_kernel != "tiled"
        && octonion_dw_kernel != "dense_fp16"
        && octonion_dw_kernel != "dense_bf16"
    {
        return Err("OCTOX_OCTONION_DW_KERNEL must be baseline, tiled, dense_fp16, or dense_bf16".into());
    }
    let manifest = load_manifest(&options.data_dir)?;
    let sequence_length = manifest.windowing.sequence_length;
    let vocab_size = manifest.vocabulary_size;
    if vocab_size == 0 || sequence_length < 2 || manifest.special_tokens.pad != PAD_ID {
        return Err(
            "processed dataset has an invalid vocabulary/window/PAD config".into(),
        );
    }
    let dataset_identity = dataset_identity(&options.data_dir, &manifest)?;
    let (_, train) = load_dataset(&options.data_dir, DatasetSplit::Train)?;
    let (_, validation) = load_dataset(&options.data_dir, DatasetSplit::Validation)?;
    let batches_per_epoch = train.batch_count(sequence_length, options.batch_size)?;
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
            sequence_length,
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
        vocab_size,
        d_model: options.d_model,
        heads: options.n_heads,
        d_ff: options.d_ff,
        layers: options.n_layers,
        sequence_length,
        batch_size: options.batch_size,
        max_updates: options.updates,
        optimizer: if options.lowrank_cpu_offload {
            "CpuAdamW (CPU RAM master state)".to_owned()
        } else {
            "Burn AdamW".to_owned()
        },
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
        initialization: if options.matrix_kernel == "lowrank" {
            if options.tie_weights {
                "CUDA device RNG seeded before construction; token/position embeddings Normal(0, 0.02); tied LM projection reuses token embedding weights; LowRank A Normal(0, 1/sqrt(in_features)), B Normal(0, 1/sqrt(rank))".to_owned()
            } else {
                "CUDA device RNG seeded before construction; token/position embeddings and LM head Normal(0, 0.02); LowRank A Normal(0, 1/sqrt(in_features)), B Normal(0, 1/sqrt(rank))".to_owned()
            }
        } else if options.tie_weights {
            "CUDA device RNG seeded before construction; token/position embeddings Normal(0, 0.02); tied LM projection reuses token embedding weights; Octonion weights Uniform(-1/sqrt(in_features), +1/sqrt(in_features))".to_owned()
        } else {
            "CUDA device RNG seeded before construction; token/position embeddings and LM head Normal(0, 0.02); Octonion weights Uniform(-1/sqrt(in_features), +1/sqrt(in_features))".to_owned()
        },
        tie_weights: options.tie_weights,
        gradient_checkpointing: options.gradient_checkpointing,
        moe_enabled: options.moe_enabled,
        moe_experts: options.moe_experts,
        moe_start_layer: if options.moe_enabled { options.moe_start_layer } else { 0 },
        moe_aux_loss_coefficient: if options.moe_enabled { 0.01 } else { 0.0 },
        resumed_from: options
            .resume_from
            .as_ref()
            .map(|path| path.display().to_string()),
        precision: if options.lowrank_cpu_offload {
            "FP32 CPU-RAM master LowRank factors/AdamW state; bounded LRU GPU factor cache; FP32 GEMM accumulation/output".to_owned()
        } else if options.matrix_kernel == "lowrank" {
            "FP32 LowRank factors and FP32 GEMM accumulation/output".to_owned()
        } else if octonion_forward_kernel.contains("bf16") || octonion_dw_kernel == "dense_bf16" {
            "FP32 master weights/optimizer; BF16 Octonion GEMM operands; FP32 GEMM accumulation/output".to_owned()
        } else {
            "FP32".to_owned()
        },
        model_record_version: 3,
        matrix_kernel: options.matrix_kernel.clone(),
        lowrank_rank: options.lowrank_rank,
        lowrank_cpu_offload: options.lowrank_cpu_offload,
        architecture: {
            let matrix_name = if options.matrix_kernel == "lowrank" { "LowRank" } else { "Octonion" };
            format!(
                "decoder-only; learned absolute positions; pre-RMSNorm (epsilon 1e-6); fused {matrix_name} QKV D->3D; causal scaled dot-product attention; {matrix_name} attention output; {matrix_name} FFN D->4D->D with GELU; residual connections; {}; {}",
                if options.tie_weights { "tied FP32 LM projection using token_embedding.weight transpose" } else { "independent dense bias-free LM head" },
                if options.moe_enabled {
                    format!("Top-1 sparse MoE with {} experts in layers {}..{}; load-balancing coefficient=0.01", options.moe_experts, options.moe_start_layer, LAYERS - 1)
                } else { "dense FFN".to_owned() },
            )
        },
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
        validation_unigram_entropy_nats: unigram_entropy(&validation, vocab_size),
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
            train.batch_count(sequence_length, options.batch_size)?,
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

    let device = if options.gradient_checkpointing {
        Device::cuda(0).autodiff().gradient_checkpointing()
    } else {
        Device::cuda(0).autodiff()
    };
    device.seed(options.seed);
    let matrix_kernel = if options.matrix_kernel == "lowrank" { MatrixKernel::LowRank } else { MatrixKernel::Octonion };
    let mut model_config = OctonionTransformerConfig::small();
    model_config.vocab_size = vocab_size;
    model_config.d_model = options.d_model;
    model_config.n_heads = options.n_heads;
    model_config.seq_len = sequence_length;
    model_config.d_ff = options.d_ff;
    model_config.n_layers = options.n_layers;
    model_config.pad_token_id = PAD_ID as usize;
    model_config.tie_weights = options.tie_weights;
    model_config.moe_enabled = options.moe_enabled;
    model_config.moe_experts = options.moe_experts;
    model_config.moe_start_layer = if options.moe_enabled { options.moe_start_layer } else { 0 };
    model_config.validate()?;
    let start_position = resume_metadata
        .as_ref()
        .map(|metadata| metadata.sampler_position.clone())
        .unwrap_or(SamplerPosition {
            next_epoch: 0,
            next_batch_index: 0,
        });
    if options.lowrank_cpu_offload {
        return run_offload_training(
            active_run,
            &options,
            &config,
            &dataset_identity,
            &train,
            &validation,
            batches_per_epoch,
            completed_updates,
            start_position,
            resume_metadata.as_ref(),
            &device,
            model_config,
        );
    }
    let (mut model, mut optimizer) = if let (Some(checkpoint_path), Some(metadata)) =
        (options.resume_from.as_deref(), resume_metadata.as_ref())
    {
        let model = load_transformer_checkpoint_with_matrix_kernel(
            checkpoint_path.join("model.bpk"),
            model_config,
            &device,
            metadata.run_config.model_record_version,
            matrix_kernel,
            options.lowrank_rank,
        )?.train();
        let model = restore_parameter_ids(model, &metadata.parameter_ids)?;
        let optimizer = build_optimizer(&options).load(checkpoint_path.join("optimizer.bpk"))?;
        (model, optimizer)
    } else {
        let model = OctonionTransformer::new_with_matrix_kernel(model_config, &device, matrix_kernel, options.lowrank_rank)?.train();
        let optimizer = build_optimizer(&options);
        (model, optimizer)
    };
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
        config.sequence_length,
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
    let (warmup_logits, warmup_router_loss) = initial_model.forward_with_aux_loss(warmup.clone())?;
    let initial_train_loss = f64::from(read_float_scalar(
        initial_model.next_token_loss(warmup_logits, warmup)?
            + warmup_router_loss.mul_scalar(config.moe_aux_loss_coefficient),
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

    let initial_validation = evaluate(
        &model,
        &validation,
        config.sequence_length,
        &device,
        options.validation_batches,
    )?;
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
        config.sequence_length,
        options.batch_size,
        options.seed,
        epoch,
        &device,
    )?;
    batches.skip_batches(start_position.next_batch_index)?;
    let mut checkpoint_steps = vec![completed_updates];

    println!(
        "Starting updates {}..={} (batches_per_epoch={batches_per_epoch}, epochs_target={:?}): \
         vocab={}, d_model={D_MODEL}, layers={LAYERS}, batch={}, \
         seq={}, validation_batches={} (0=full), octonion_forward_kernel={}, \
         octonion_dw_kernel={}, MoE={} experts={} start_layer={} AdamW lr={} wd={} seed={} run_id={}",
        completed_updates + 1,
        options.updates,
        options.epochs,
        config.vocab_size,
        options.batch_size,
        config.sequence_length,
        options.validation_batches,
        octonion_forward_kernel,
        octonion_dw_kernel,
        options.moe_enabled,
        options.moe_experts,
        options.moe_start_layer,
        options.learning_rate,
        options.weight_decay,
        options.seed,
        run_id
    );
    for step in completed_updates + 1..=options.updates {
        let batch_started = Instant::now();
        let (tokens, target_count) = next_train_batch(
            &train,
            config.sequence_length,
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
        let (logits, router_auxiliary_loss, active_experts_by_layer) =
            model.forward_with_aux_loss_and_routing(tokens.clone())?;
        let allowed_missing_parameter_ids =
            model.inactive_moe_parameter_ids(&active_experts_by_layer)?;
        let forward_seconds = forward_started.elapsed().as_secs_f64();
        let loss_started = Instant::now();
        let loss = model.next_token_loss(logits, tokens)?
            + router_auxiliary_loss.mul_scalar(config.moe_aux_loss_coefficient);
        // Do not read the loss back to the host yet. The scalar read synchronizes
        // the CUDA stream; enqueue backward and the gradient-norm reduction first
        // so their work can overlap the host-side gap that the loss read creates.
        let loss_for_value = loss.clone();

        let backward_started = Instant::now();
        let mut gradients = loss.backward();
        let backward_seconds = backward_started.elapsed().as_secs_f64();
        let grad_norm_started = Instant::now();
        let (gradient_norm_before_clip, gradient_norm_after_clip) =
            clip_global_gradient_norm(
                &model,
                &mut gradients,
                options.grad_clip,
                &allowed_missing_parameter_ids,
            )?;
        // Read loss and both clipping metrics together. The clipping scale is
        // computed and applied on-device, so this is the only scalar readback
        // required by the training hot path.
        let metric_values = read_float_values(Tensor::cat(
            vec![loss_for_value, gradient_norm_before_clip, gradient_norm_after_clip],
            0,
        ))?;
        if metric_values.len() != 3 {
            return Err("training metric readback returned an unexpected number of values".into());
        }
        let loss_value = metric_values[0];
        let gradient_norm_before_clip = metric_values[1];
        let gradient_norm_after_clip = metric_values[2];
        let grad_norm_seconds = grad_norm_started.elapsed().as_secs_f64();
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
        let check_parameters = step % options.validation_interval == 0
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
            match evaluate(
                &model,
                &validation,
                config.sequence_length,
                &device,
                options.validation_batches,
            ) {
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
        let mut best_checkpoint_improved = false;
        let evaluation = evaluation.map(|evaluation| {
            if evaluation.loss > best_validation_loss * 2.0 {
                divergence_streak = divergence_streak.saturating_add(1);
            } else {
                divergence_streak = 0;
            }
            if evaluation.loss < best_validation_loss {
                best_validation_loss = evaluation.loss;
                best_validation_step = step;
                best_checkpoint_improved = true;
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
            || divergence_streak >= 2
            || best_checkpoint_improved;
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
            if let Err(error) = retain_checkpoint_directories(
                &options.output_dir,
                KEEP_LATEST_CHECKPOINTS,
                Some(best_validation_step),
            ) {
                eprintln!("WARNING: checkpoint retention cleanup failed: {error}");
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
        checkpoint_steps
            .into_iter()
            .filter(|step| options.output_dir.join(format!("checkpoint-{step:06}")).is_dir())
            .collect::<Vec<_>>()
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
        "checkpoint_retention": {
            "keep_latest": KEEP_LATEST_CHECKPOINTS,
            "keep_best_validation": true
        },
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
