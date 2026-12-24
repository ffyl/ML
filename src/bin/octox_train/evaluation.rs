fn evaluate_epoch_batches(
    model: &OctonionTransformer,
    mut batches: octox::data::wiki::EpochBatchIterator<'_>,
) -> AppResult<(f64, u64, usize)> {
    let validation_model = model.valid();
    let mut aggregate = TokenWeightedLoss::default();
    let mut batch_count = 0usize;
    while let Some((tokens, count)) = batches.next_with_target_count() {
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

#[allow(dead_code)]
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

fn evaluate_offload(
    model: &mut OffloadedLowRankModel,
    validation: &octox::data::wiki::TokenizedDataset,
    sequence_length: usize,
    device: &Device,
    max_batches: usize,
) -> AppResult<Evaluation> {
    let started = Instant::now();
    let (mut batches, full_split) = if max_batches == 0 {
        (
            validation.batches_for_epoch(
                sequence_length,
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
                sequence_length,
                VALIDATION_BATCH_SIZE,
                VALIDATION_SAMPLE_SEED,
                max_batches,
                device,
            )?,
            false,
        )
    };
    let mut aggregate = TokenWeightedLoss::default();
    let mut batch_count = 0usize;
    while let Some((tokens, count)) = batches.next_with_target_count() {
        if count == 0 {
            return Err("validation batch contains no non-PAD targets".into());
        }
        let logits = model.forward_eval(tokens.clone(), device)?;
        let loss = model.next_token_loss(logits, tokens, device)?;
        let loss = read_float_scalar(loss)?;
        aggregate.add_batch_mean(f64::from(loss), count)?;
        batch_count += 1;
    }
    Ok(Evaluation {
        loss: aggregate.mean()?,
        valid_targets: aggregate.target_count(),
        batches: batch_count,
        full_split,
        duration_seconds: started.elapsed().as_secs_f64(),
    })
}

fn evaluate(
    model: &OctonionTransformer,
    validation: &octox::data::wiki::TokenizedDataset,
    sequence_length: usize,
    device: &Device,
    max_batches: usize,
) -> AppResult<Evaluation> {
    let started = Instant::now();
    let (batches, full_split) = if max_batches == 0 {
        (
            validation.batches_for_epoch(
                sequence_length,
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
                sequence_length,
                VALIDATION_BATCH_SIZE,
                VALIDATION_SAMPLE_SEED,
                max_batches,
                device,
            )?,
            false,
        )
    };
    let (loss, valid_targets, batches) = evaluate_epoch_batches(model, batches)?;
    Ok(Evaluation {
        loss,
        valid_targets,
        batches,
        full_split,
        duration_seconds: started.elapsed().as_secs_f64(),
    })
}

fn unigram_entropy(validation: &octox::data::wiki::TokenizedDataset, vocab_size: usize) -> f64 {
    let mut counts = vec![0_u64; vocab_size];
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

