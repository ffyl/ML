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
    model: &LowRankTransformer,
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
    model: &LowRankTransformer,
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

fn checkpoint_filenames(run_config: &RunConfig) -> (&'static str, &'static str) {
    if run_config.lowrank_cpu_offload {
        ("model.bin", "optimizer.bin")
    } else {
        ("model.bpk", "optimizer.bpk")
    }
}

fn checkpoint_offload(
    output_dir: &Path,
    step: usize,
    model: &OffloadedLowRankModel,
    optimizer: &CpuAdamW,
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
    let (model_file, opt_file) = checkpoint_filenames(run_config);
    model
        .save_checkpoint(staging_path.join(model_file))
        .map_err(|error| format!("save offloaded model checkpoint at step {step}: {error}"))?;
    optimizer
        .save_file(staging_path.join(opt_file))
        .map_err(|error| format!("save CPU AdamW checkpoint at step {step}: {error}"))?;
    let model_sha256 = sha256_file(&staging_path.join(model_file))?;
    let optimizer_sha256 = sha256_file(&staging_path.join(opt_file))?;
    let parameter_ids: Vec<u64> = (0..optimizer.params.len() as u64).collect();
    let metadata = CheckpointMetadata {
        format_version: 1,
        completed_updates: step,
        sampler_position: sampler_position(step, batches_per_epoch)?,
        run_config: run_config.clone(),
        dataset: dataset.clone(),
        parameter_ids,
        runtime_rng_state: "LowRank CPU offload: master weights and CpuAdamW optimizer state serialized directly from CPU RAM independent of VRAM residency.".to_owned(),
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
    for filename in [model_file, opt_file, "checkpoint.json"] {
        let file = staging_path.join(filename);
        if !file.is_file() || fs::metadata(&file)?.len() == 0 {
            return Err(format!("checkpoint step {step} is missing a non-empty {filename}").into());
        }
    }
    fs::rename(&staging_path, &path)?;
    for filename in [model_file, opt_file, "checkpoint.json"] {
        if !path.join(filename).is_file() {
            return Err(format!("checkpoint step {step} was published without {filename}").into());
        }
    }
    Ok(())
}

fn checkpoint_offload_if_missing(
    output_dir: &Path,
    step: usize,
    model: &OffloadedLowRankModel,
    optimizer: &CpuAdamW,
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
    checkpoint_offload(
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
    let (model_file, opt_file) = checkpoint_filenames(&metadata.run_config);
    for filename in [model_file, opt_file] {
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
        && metadata.model_sha256 != sha256_file(&path.join(model_file))?
    {
        return Err("checkpoint model SHA-256 does not match its metadata".into());
    }
    if !metadata.optimizer_sha256.is_empty()
        && metadata.optimizer_sha256 != sha256_file(&path.join(opt_file))?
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
        let (model_file, opt_file) = checkpoint_filenames(&metadata.run_config);
        let model_path = path.join(model_file);
        let optimizer_path = path.join(opt_file);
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
    // Micro-batch size is a memory/throughput execution knob; it does not change
    // the effective batch or optimizer state, so changing it on resume is safe.
    comparable.micro_batch_size = current.micro_batch_size;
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
    comparable.matrix_kernel = current.matrix_kernel.clone();
    comparable.lowrank_rank = current.lowrank_rank;
    // The loader upgrades legacy Octonion records into the current module layout.
    comparable.model_record_version = current.model_record_version;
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



const KEEP_LATEST_CHECKPOINTS: usize = 2;

/// Keep the newest resumable checkpoints and the best validation checkpoint.
/// This runs only after a new checkpoint has been fully published.
fn retain_checkpoint_directories(
    output_dir: &Path,
    keep_latest: usize,
    best_step: Option<usize>,
) -> AppResult<Vec<usize>> {
    let mut steps = fs::read_dir(output_dir)?
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let file_type = entry.file_type().ok()?;
            if !file_type.is_dir() {
                return None;
            }
            let name = entry.file_name();
            let name = name.to_str()?;
            let step = name.strip_prefix("checkpoint-")?.parse::<usize>().ok()?;
            Some(step)
        })
        .collect::<Vec<_>>();
    steps.sort_unstable();

    let mut retained = std::collections::BTreeSet::new();
    for step in steps.iter().rev().take(keep_latest) {
        retained.insert(*step);
    }
    if let Some(best_step) = best_step {
        if steps.binary_search(&best_step).is_ok() {
            retained.insert(best_step);
        }
    }

    for step in &steps {
        if !retained.contains(step) {
            let path = output_dir.join(format!("checkpoint-{step:06}"));
            fs::remove_dir_all(&path).map_err(|error| {
                format!("could not remove obsolete checkpoint {}: {error}", path.display())
            })?;
        }
    }

    Ok(retained.into_iter().collect())
}
