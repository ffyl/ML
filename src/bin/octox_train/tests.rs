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

    fn snapshot(model: &LowRankTransformer) -> Vec<Vec<f32>> {
        let mut snapshot = ParameterSnapshot { values: Vec::new() };
        model.visit(&mut snapshot);
        snapshot.values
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

    fn small_config() -> LowRankTransformerConfig {
        LowRankTransformerConfig {
            vocab_size: 32,
            d_model: 16,
            n_heads: 2,
            seq_len: 8,
            d_ff: 64,
            n_layers: 1,
            pad_token_id: 0,
            tie_weights: false,
            moe_enabled: false,
            moe_experts: 4,
            moe_start_layer: 0,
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
            micro_batch_size: 2,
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
            tie_weights: false,
            gradient_checkpointing: false,
            moe_enabled: false,
            moe_experts: 4,
            moe_start_layer: 0,
            moe_aux_loss_coefficient: 0.0,
            resumed_from: None,
            precision: "FP32".to_owned(),
            architecture: "test".to_owned(),
            model_record_version: 3,
            attention_kernel: "tiled_causal_online_softmax".to_owned(),
            lowrank_gemm_kernel: "bf16_operands_f32_accumulation".to_owned(),
            matrix_kernel: "lowrank".to_owned(),
            lowrank_rank: 64,
            lowrank_cpu_offload: false,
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
        model: LowRankTransformer,
        optimizer: &mut ModuleOptimizer,
        batch: Tensor<2, Int>,
    ) -> AppResult<(LowRankTransformer, f32, f32)> {
        let logits = model.forward(batch.clone())?;
        let loss = model.next_token_loss(logits, batch)?;
        let loss_for_value = loss.clone().detach();
        let gradients = loss.backward();
        let gradients = GradientsParams::from_grads(gradients, &model);
        let norm = gradient_norm(&model, &gradients, &HashSet::new())?;
        // The norm read synchronizes the device, so fetch the loss afterward.
        let loss_value = read_float_scalar(loss_for_value)?;
        let model = optimizer.step(0.001, model, gradients);
        Ok((model, loss_value, norm))
    }

    fn final_loss(model: &LowRankTransformer, batch: Tensor<2, Int>) -> AppResult<f32> {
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
    fn checkpoint_retention_keeps_latest_two_and_best_validation_checkpoint() -> AppResult<()> {
        let root = temp_dir();
        fs::create_dir_all(&root)?;
        for step in [0, 100, 200, 300, 400] {
            fs::create_dir(root.join(format!("checkpoint-{step:06}")))?;
        }
        fs::create_dir(root.join(".checkpoint-000500.tmp-123"))?;

        let retained = retain_checkpoint_directories(&root, 2, Some(100))?;
        assert_eq!(retained, vec![100, 300, 400]);
        assert!(root.join("checkpoint-000100").is_dir());
        assert!(root.join("checkpoint-000300").is_dir());
        assert!(root.join("checkpoint-000400").is_dir());
        assert!(!root.join("checkpoint-000000").exists());
        assert!(!root.join("checkpoint-000200").exists());
        assert!(root.join(".checkpoint-000500.tmp-123").is_dir());

        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn checkpoint_retention_keeps_latest_when_best_is_missing() -> AppResult<()> {
        let root = temp_dir();
        fs::create_dir_all(&root)?;
        for step in [0, 100, 200, 300] {
            fs::create_dir(root.join(format!("checkpoint-{step:06}")))?;
        }

        let retained = retain_checkpoint_directories(&root, 2, Some(999))?;
        assert_eq!(retained, vec![200, 300]);
        assert!(!root.join("checkpoint-000000").exists());
        assert!(!root.join("checkpoint-000100").exists());

        fs::remove_dir_all(root)?;
        Ok(())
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
            "tie_weights",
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
    fn tied_embeddings_remove_exactly_one_vocabulary_projection_matrix() -> AppResult<()> {
        let _guard = CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        let mut untied_config = small_config();
        untied_config.tie_weights = false;
        device.seed(731);
        let untied = LowRankTransformer::new(untied_config.clone(), &device)?;
        let untied_parameters = snapshot(&untied).iter().map(Vec::len).sum::<usize>();

        let mut tied_config = untied_config;
        tied_config.tie_weights = true;
        device.seed(731);
        let tied = LowRankTransformer::new(tied_config, &device)?;
        let tied_parameters = snapshot(&tied).iter().map(Vec::len).sum::<usize>();

        assert_eq!(
            untied_parameters - tied_parameters,
            small_config().vocab_size * small_config().d_model
        );
        assert_eq!(untied_parameters - tied_parameters, 32 * 16);
        assert_eq!(VOCAB_SIZE * D_MODEL, 8192 * 2048);
        assert_eq!(VOCAB_SIZE * D_MODEL, 16_777_216);
        Ok(())
    }

    #[test]
    fn tied_embedding_gradient_matches_cpu_reference_for_lookup_and_projection() -> AppResult<()> {
        let _guard = CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(7_319);
        let embedding = burn::nn::EmbeddingConfig::new(4, 3).init(&device);
        let token_ids = Tensor::from_data(TensorData::new(vec![1_i32, 2], [1, 2]), &device);
        let hidden_values = vec![0.5_f32, -1.0, 2.0, 1.5, 0.25, -0.5];
        // Flatten batch and sequence positions: the projection operates on
        // [batch * sequence, d_model] before its result is reshaped to logits.
        let hidden = Tensor::from_data(
            TensorData::new(hidden_values.clone(), [2, 3]),
            &device,
        );
        let embedded = embedding.forward(token_ids);
        let logits = hidden.matmul(embedding.weight.val().transpose());
        let loss = embedded.sum() + logits.sum();
        let gradients = loss.backward();
        let actual = embedding
            .weight
            .val()
            .grad(&gradients)
            .ok_or("tied embedding did not receive a gradient")?
            .try_into_data()
            .map_err(|error| format!("could not read tied embedding gradient: {error}"))?
            .try_to_vec::<f32>()?;

        // CPU reference: lookup contributes one to every component of rows 1 and 2;
        // the tied output projection contributes the sum of hidden states to each row.
        let mut expected = vec![0.0_f32; 4 * 3];
        for token in [1_usize, 2] {
            for dim in 0..3 {
                expected[token * 3 + dim] += 1.0;
            }
        }
        for vocab in 0..4 {
            for dim in 0..3 {
                expected[vocab * 3 + dim] += hidden_values[dim] + hidden_values[3 + dim];
            }
        }
        assert_close(&actual, &expected, 1e-5);
        assert!(actual[3..6].iter().all(|value| *value > 0.0));
        assert!(actual[6..9].iter().all(|value| *value > 0.0));
        Ok(())
    }

    #[test]
    fn resume_configuration_rejects_tied_weight_mode_changes() -> AppResult<()> {
        let mut saved = test_run_config(2026, 8);
        let mut current = saved.clone();
        current.tie_weights = true;
        assert!(validate_resume_config(&saved, &current, false).is_err());
        saved.tie_weights = true;
        assert!(validate_resume_config(&saved, &current, false).is_ok());
        Ok(())
    }

    #[test]
    fn resume_configuration_rejects_lowrank_cpu_offload_changes() -> AppResult<()> {
        let mut saved = test_run_config(2026, 8);
        saved.matrix_kernel = "lowrank".to_owned();
        let mut current = saved.clone();
        current.lowrank_cpu_offload = true;
        assert!(validate_resume_config(&saved, &current, false).is_err());
        saved.lowrank_cpu_offload = true;
        assert!(validate_resume_config(&saved, &current, false).is_ok());
        Ok(())
    }

    #[test]
    fn offload_checkpoint_roundtrips_metadata_and_sha256() -> AppResult<()> {
        let _guard = CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(44_044);
        let model_config = LowRankTransformerConfig {
            n_layers: 2,
            ..small_config()
        };
        let rank = 4;
        let budget = min_block_vram_budget_bytes(&model_config, rank);
        let (model, optimizer) = OffloadedLowRankModel::new_initialized(
            model_config.clone(),
            rank,
            &device,
            budget,
            0.95,
            0.1,
            true,
        )?;
        let mut run_config = test_run_config(44_044, 4);
        run_config.matrix_kernel = "lowrank".to_owned();
        run_config.lowrank_rank = rank;
        run_config.lowrank_cpu_offload = true;
        let dataset = test_dataset_identity();
        let root = temp_dir();
        fs::create_dir_all(&root)?;
        checkpoint_offload(&root, 2, &model, &optimizer, &run_config, &dataset, 4)?;
        let ckpt_dir = root.join("checkpoint-000002");
        assert!(ckpt_dir.join("model.bin").is_file());
        assert!(ckpt_dir.join("optimizer.bin").is_file());
        assert!(!ckpt_dir.join("model.bpk").exists());
        let meta = read_checkpoint_metadata(&ckpt_dir)?;
        assert_eq!(meta.completed_updates, 2);
        assert!(meta.run_config.lowrank_cpu_offload);
        let inv = checkpoint_inventory(&root, &[2], &dataset, &run_config.run_id, 4)?;
        assert_eq!(inv.len(), 1);
        assert!(inv[0].model_size_bytes > 0);
        assert!(inv[0].optimizer_size_bytes > 0);
        let _ = fs::remove_dir_all(&root);
        Ok(())
    }

    #[test]
    fn model_parameter_finiteness_check_runs_on_cuda() -> AppResult<()> {
        let _guard = CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(88_081);
        let model = LowRankTransformer::new(small_config(), &device)?.train();
        assert!(parameters_are_finite(&model)?);
        Ok(())
    }

    #[test]
    fn gpu_global_gradient_clipping_scales_gradients_on_device() -> AppResult<()> {
        let _guard = CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(88_082);
        let model = LowRankTransformer::new(small_config(), &device)?.train();
        let batch = test_batch(&device, 1);
        let loss = model.next_token_loss(model.forward(batch.clone())?, batch)?;
        let mut gradients = GradientsParams::from_grads(loss.backward(), &model);

        let (norm_before, norm_after) =
            clip_global_gradient_norm(&model, &mut gradients, 0.01, &HashSet::new())?;
        let norm_before = read_float_scalar(norm_before)?;
        let norm_after = read_float_scalar(norm_after)?;
        let actual_norm = gradient_norm(&model, &gradients, &HashSet::new())?;

        assert!(norm_before > 0.01, "test gradient norm was not above clip threshold");
        assert!(
            (norm_after - 0.01).abs() < 1e-4,
            "reported clipped norm was {norm_after}"
        );
        assert!(
            (actual_norm - 0.01).abs() < 1e-4,
            "actual clipped gradient norm was {actual_norm}"
        );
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
        let mut uninterrupted = LowRankTransformer::new(config.clone(), &device)?.train();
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
        let mut repeated = LowRankTransformer::new(config.clone(), &device)?.train();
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
        let resumed = LowRankTransformer::new(config.clone(), &fresh_device)?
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
        let model = LowRankTransformer::new(small_config(), &device)?.train();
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
    #[test]
    fn muon_optimizer_steps_lowrank_factors_and_keeps_base_finite() -> AppResult<()> {
        let _guard = CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = Device::cuda(0).autodiff();
        device.seed(0x6d_75_6f_6e);
        let options = parse_options_from(
            ["--updates", "1", "--optimizer", "muon", "--weight-decay", "0.01"]
                .into_iter()
                .map(str::to_owned),
        )?;
        let mut optimizer = build_optimizer(&options);
        let model = LowRankTransformer::new(small_config(), &device)?.train();
        let before = snapshot(&model);
        let (updated, loss, norm) = one_update(model, &mut optimizer, test_batch(&device, 0))?;
        assert!(loss.is_finite(), "Muon step produced non-finite loss: {loss}");
        assert!(norm.is_finite() && norm > 0.0, "invalid gradient norm {norm}");
        let after = snapshot(&updated);
        assert_ne!(before, after, "Muon step did not update any parameter");
        assert!(
            after
                .iter()
                .all(|values| values.iter().all(|value| value.is_finite())),
            "Muon step produced non-finite parameters"
        );
        Ok(())
    }
}


#[cfg(test)]
mod default_kernel_selection_tests {
    use super::*;

    #[test]
    fn default_kernel_selection_matches_lowrank_stack() {
        assert_eq!(default_attention_kernel(), "tiled_causal_online_softmax");
        assert_eq!(default_lowrank_gemm_kernel(), "bf16_operands_f32_accumulation");
        assert_eq!(default_matrix_kernel(), "lowrank");
        assert_eq!(default_model_record_version(), 3);
    }
}
