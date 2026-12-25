#[allow(clippy::too_many_arguments)]
fn run_offload_training(
    active_run: &mut Option<ActiveRun>,
    options: &Options,
    config: &RunConfig,
    dataset_identity: &DatasetIdentity,
    train: &octox::data::wiki::TokenizedDataset,
    validation: &octox::data::wiki::TokenizedDataset,
    batches_per_epoch: usize,
    completed_updates: usize,
    start_position: SamplerPosition,
    resume_metadata: Option<&CheckpointMetadata>,
    device: &Device,
    model_config: LowRankTransformerConfig,
) -> AppResult<()> {
    let run_id = config.run_id.clone();
    // Bounded GPU cache budget: default to one transformer block's LowRank factors
    // so only the currently executing block's factors must fit in VRAM simultaneously.
    let min_budget_bytes = min_block_vram_budget_bytes(&model_config, options.lowrank_rank);
    let vram_budget_bytes = match std::env::var("OCTOX_OFFLOAD_VRAM_BUDGET_MIB") {
        Ok(raw) => {
            let mib: usize = raw.trim().parse().map_err(|_| {
                format!("OCTOX_OFFLOAD_VRAM_BUDGET_MIB must be a positive integer, got '{raw}'")
            })?;
            let bytes = mib
                .checked_mul(1024 * 1024)
                .ok_or("OCTOX_OFFLOAD_VRAM_BUDGET_MIB overflowed usize")?;
            bytes.max(min_budget_bytes)
        }
        Err(_) => min_budget_bytes,
    };
    let (mut model, mut optimizer) = if let (Some(checkpoint_path), Some(_metadata)) =
        (options.resume_from.as_deref(), resume_metadata)
    {
        let optimizer = CpuAdamW::load_file(checkpoint_path.join("optimizer.bin"))?;
        let model = OffloadedLowRankModel::load_checkpoint(
            checkpoint_path.join("model.bin"),
            model_config.clone(),
            options.lowrank_rank,
            vram_budget_bytes,
            &optimizer,
        )?;
        (model, optimizer)
    } else {
        OffloadedLowRankModel::new_initialized(
            model_config.clone(),
            options.lowrank_rank,
            device,
            vram_budget_bytes,
            options.beta_2,
            options.weight_decay,
            options.exclude_weight_decay,
        )?
    };
    write_run_config(&options.output_dir.join("run.json"), config)?;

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
        device,
    )?;
    warmup_batches.skip_batches(start_position.next_batch_index)?;
    let warmup = warmup_batches
        .next()
        .ok_or("training split produced no warmup batch at sampler position")?;
    let warmup_logits = model.forward_eval(warmup.clone(), device)?;
    let initial_train_loss = f64::from(read_float_scalar(
        model.next_token_loss(warmup_logits, warmup, device)?,
    )?);
    if !initial_train_loss.is_finite() || !model.all_parameters_finite() {
        return Err("initial offloaded model or initial training loss is non-finite".into());
    }

    let started = Instant::now();
    checkpoint_offload(
        &options.output_dir,
        completed_updates,
        &model,
        &optimizer,
        config,
        dataset_identity,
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

    let initial_validation = evaluate_offload(
        &mut model,
        validation,
        config.sequence_length,
        device,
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
        device,
    )?;
    batches.skip_batches(start_position.next_batch_index)?;
    let mut checkpoint_steps = vec![completed_updates];

    println!(
        "Starting LowRank CPU offload updates {}..={} (batches_per_epoch={batches_per_epoch}, \
         vram_factor_budget_mib={:.2}, rank={}, batch={}, seq={}, \
         lr={}, wd={}, seed={}, run_id={run_id})",
        completed_updates + 1,
        options.updates,
        vram_budget_bytes as f64 / (1024.0 * 1024.0),
        options.lowrank_rank,
        options.batch_size,
        config.sequence_length,
        options.learning_rate,
        options.weight_decay,
        options.seed,
    );

    for step in completed_updates + 1..=options.updates {
        let batch_started = Instant::now();
        let TrainingBatch {
            tokens,
            target_count,
            ..
        } = next_train_batch(
            train,
            config.sequence_length,
            device,
            options.batch_size,
            options.seed,
            &mut epoch,
            &mut batches,
        )?;
        if target_count == 0 {
            return Err(format!("training batch at step {step} contains no targets").into());
        }
        optimizer.zero_grad();
        let step_out = model.forward_backward_step(tokens, device, &mut optimizer)?;
        if step_out.missing_grads > 0 {
            return Err(format!(
                "offloaded backward at step {step} produced {} missing parameter gradients",
                step_out.missing_grads
            )
            .into());
        }
        let loss_value = step_out.loss_value;
        if !loss_value.is_finite() {
            let step_duration = batch_started.elapsed().as_secs_f64();
            let checkpoint_persisted = model.all_parameters_finite();
            if checkpoint_persisted {
                checkpoint_offload_if_missing(
                    &options.output_dir,
                    step - 1,
                    &model,
                    &optimizer,
                    config,
                    dataset_identity,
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

        let grad_norm_started = Instant::now();
        let (gradient_norm_before_clip, gradient_norm_after_clip) =
            optimizer.clip_global_grad_norm(options.grad_clip)?;
        let grad_norm_seconds = grad_norm_started.elapsed().as_secs_f64();
        if !gradient_norm_before_clip.is_finite() || !gradient_norm_after_clip.is_finite() {
            let step_duration = batch_started.elapsed().as_secs_f64();
            let checkpoint_persisted = model.all_parameters_finite();
            if checkpoint_persisted {
                checkpoint_offload_if_missing(
                    &options.output_dir,
                    step - 1,
                    &model,
                    &optimizer,
                    config,
                    dataset_identity,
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

        let effective_lr = effective_learning_rate(
            options.learning_rate,
            options.warmup_steps,
            options.updates,
            step,
            options.min_lr_ratio,
        );
        let optimizer_started = Instant::now();
        model.apply_optimizer_step(&mut optimizer, effective_lr)?;
        let optimizer_seconds = optimizer_started.elapsed().as_secs_f64();

        let check_parameters = step % options.validation_interval == 0
            || step % 500 == 0
            || step % batches_per_epoch == 0
            || step == options.updates;
        if check_parameters && !model.all_parameters_finite() {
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
                Some(f64::from(gradient_norm_before_clip)),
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
            match evaluate_offload(
                &mut model,
                validation,
                config.sequence_length,
                device,
                options.validation_batches,
            ) {
                Ok(evaluation) => Some(evaluation),
                Err(error) => {
                    checkpoint_offload_if_missing(
                        &options.output_dir,
                        step,
                        &model,
                        &optimizer,
                        config,
                        dataset_identity,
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
                        Some(f64::from(gradient_norm_before_clip)),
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
            checkpoint_offload_if_missing(
                &options.output_dir,
                step,
                &model,
                &optimizer,
                config,
                dataset_identity,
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
            checkpoint_offload_if_missing(
                &options.output_dir,
                step,
                &model,
                &optimizer,
                config,
                dataset_identity,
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
            gradient_norm: Some(f64::from(gradient_norm_before_clip)),
            gradient_norm_before_clip: Some(f64::from(gradient_norm_before_clip)),
            gradient_norm_after_clip: Some(f64::from(gradient_norm_after_clip)),
            effective_learning_rate: Some(effective_lr),
            forward_seconds: Some(step_out.forward_seconds),
            loss_seconds: Some(0.0),
            backward_seconds: Some(step_out.backward_seconds),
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
                 perplexity={:.3} val_targets={} val_seconds={:.2} grad_norm={gradient_norm_before_clip:.4e} \
                 targets/s={targets_per_second:.1} step_seconds={step_seconds:.2} elapsed={:.1}s \
                 cuda_process_mib={:?} evictions={} hits={} uploads={}",
                evaluation.loss,
                evaluation.loss.exp(),
                evaluation.valid_targets,
                evaluation.duration_seconds,
                started.elapsed().as_secs_f64(),
                memory.process_memory_mib,
                model.factors.stats.evictions,
                model.factors.stats.cache_hits,
                model.factors.stats.uploads,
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
        dataset_identity,
        &run_id,
        batches_per_epoch,
    )?;
    let final_validation = validation_history
        .last()
        .ok_or("missing final validation record")?;
    let all_requested_updates_completed = active_run
        .as_ref()
        .is_some_and(|run| run.last_successful_step == options.updates);
    let mut summary = serde_json::json!({
        "status": "completed",
        "lowrank_cpu_offload": true,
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
        "run_config": "run.json",
        "metrics_csv": "metrics.csv",
        "metrics_jsonl": "metrics.jsonl",
        "limitations": [
            "Experimental LowRank CPU offload: master weights and AdamW state live in CPU RAM with a bounded LRU GPU cache for active LowRank factors and demand-paged MoE experts."
        ],
        "deviations": [],
    });
    if let Some(obj) = summary.as_object_mut() {
        obj.insert("offload_vram_factor_budget_bytes".to_owned(), serde_json::json!(vram_budget_bytes));
        obj.insert("offload_peak_resident_bytes".to_owned(), serde_json::json!(model.factors.stats.peak_resident_bytes));
        obj.insert("offload_cache_hits".to_owned(), serde_json::json!(model.factors.stats.cache_hits));
        obj.insert("offload_evictions".to_owned(), serde_json::json!(model.factors.stats.evictions));
        obj.insert("offload_uploads".to_owned(), serde_json::json!(model.factors.stats.uploads));
        obj.insert("offload_expert_cache_hits".to_owned(), serde_json::json!(model.factors.stats.expert_cache_hits));
        obj.insert("offload_expert_cache_misses".to_owned(), serde_json::json!(model.factors.stats.expert_cache_misses));
        obj.insert("offload_expert_loads".to_owned(), serde_json::json!(model.factors.stats.expert_loads));
        obj.insert("offload_expert_evictions".to_owned(), serde_json::json!(model.factors.stats.expert_evictions));
        obj.insert("offload_expert_prefetch_wait_ms".to_owned(), serde_json::json!(model.factors.stats.expert_prefetch_wait_ms));
        obj.insert("offload_expert_tokens".to_owned(), serde_json::json!(model.factors.stats.expert_tokens));
        if let Some(prof) = model.offload_profile() {
            obj.insert(
                "offload_profile".to_owned(),
                serde_json::json!({
                    "enabled": prof.enabled,
                    "steps": prof.steps,
                    "h2d_gpu_ms": prof.h2d_gpu_ms,
                    "d2h_gpu_ms": prof.d2h_gpu_ms,
                    "sync_wait_ms": prof.sync_wait_ms,
                    "h2d_bytes": prof.h2d_bytes,
                    "d2h_bytes": prof.d2h_bytes,
                    "h2d_count": prof.h2d_count,
                    "d2h_count": prof.d2h_count,
                    "prefetch_issued": prof.prefetch_issued,
                    "prefetch_hits": prof.prefetch_hits,
                    "peak_pinned_bytes": prof.peak_pinned_bytes,
                    "head_bwd_ms": prof.head_bwd_ms,
                    "ckpt_wait_ms": prof.ckpt_wait_ms,
                    "blk_admit_ms": prof.blk_admit_ms,
                    "blk_recomp_ms": prof.blk_recomp_ms,
                    "blk_bwd_ms": prof.blk_bwd_ms,
                    "blk_d2h_wait_ms": prof.blk_d2h_wait_ms,
                    "emb_bwd_ms": prof.emb_bwd_ms,
                }),
            );
        }
    }
    let summary_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(options.output_dir.join("summary.json"))?;
    let mut summary_writer = BufWriter::new(summary_file);
    serde_json::to_writer_pretty(&mut summary_writer, &summary)?;
    summary_writer.flush()?;
    println!(
        "Completed {} offloaded updates in {:.1}s; logs and checkpoints: {}",
        options.updates,
        started.elapsed().as_secs_f64(),
        options.output_dir.display()
    );
    Ok(())
}
