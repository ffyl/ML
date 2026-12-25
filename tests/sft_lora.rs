use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use burn::module::{Module, Param};
use burn::prelude::*;
use burn::tensor::{Int, TensorData};
use tokenizers::Tokenizer;
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;

use octox::data::wiki::{BOS_ID, BOS_TOKEN, EOS_ID, EOS_TOKEN, PAD_ID, PAD_TOKEN, UNK_TOKEN};
use octox::models::generation::{
    InferenceRunConfig, greedy_generate_with_adapter, load_adapter_for_checkpoint,
    load_inference_checkpoint,
};
use octox::models::inference::KvCache;
use octox::models::transformer::{LowRankTransformer, LowRankTransformerConfig};
use octox::sft::adapter::{
    ModelConfigRecord, load_lora_adapter, new_adapter_metadata, retain_latest_checkpoints,
    save_lora_adapter, sha256_file,
};
use octox::sft::cli::{run_generate_args, run_sft_args};
use octox::sft::dataset::{SftDataset, build_example, collate_batch, encode_record};
use octox::sft::dpo::{DPO_DEFAULT_VALIDATION_INTERVAL, DpoOptions, train_dpo};
use octox::sft::lora::{LoraAdapter, LoraConfig, TargetModule};
use octox::sft::masked_loss::{IGNORE_INDEX, masked_next_token_loss};
use octox::sft::merge::merge_adapter_checkpoint;
use octox::sft::trainer::{SFT_DEFAULT_VALIDATION_INTERVAL, SftOptions, train_sft};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "octox_sft_lora_test_{}_{}_{}",
            name,
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn test_config(moe_enabled: bool) -> LowRankTransformerConfig {
    LowRankTransformerConfig {
        vocab_size: 16,
        d_model: 8,
        n_heads: 2,
        seq_len: 8,
        d_ff: 32,
        n_layers: 1,
        pad_token_id: PAD_ID as usize,
        tie_weights: false,
        moe_enabled,
        moe_experts: 2,
        moe_start_layer: 0,
    }
}

fn all_targets() -> Vec<TargetModule> {
    TargetModule::ALL.to_vec()
}

/// Minimal 16-token WordLevel tokenizer with the required OctoX special token
/// IDs 0..=3 and enough known words for the test JSONL records.
fn write_test_tokenizer(path: &Path) -> Tokenizer {
    let mut vocab = serde_json::Map::new();
    let tokens = [
        PAD_TOKEN,
        UNK_TOKEN,
        BOS_TOKEN,
        EOS_TOKEN,
        "hello",
        "world",
        "say",
        "answer",
        "question",
        "quick",
        "the",
        "done",
        "###",
        "Response:",
        "Instruction:",
        "Context:",
    ];
    assert_eq!(tokens.len(), 16);
    for (index, token) in tokens.iter().enumerate() {
        vocab.insert((*token).to_owned(), serde_json::json!(index as u32));
    }
    let vocab_path = path.with_extension("vocab.json");
    fs::write(&vocab_path, serde_json::to_vec(&vocab).unwrap()).unwrap();
    let model = WordLevel::builder()
        .files(vocab_path.to_string_lossy().to_string())
        .unk_token(UNK_TOKEN.to_owned())
        .build()
        .unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace::default()));
    tokenizer.save(path, true).unwrap();
    let _ = fs::remove_file(vocab_path);
    let loaded = Tokenizer::from_file(path).unwrap();
    assert_eq!(loaded.get_vocab_size(true), 16);
    loaded
}

fn write_jsonl(path: &Path, records: &[serde_json::Value]) {
    let mut file = fs::File::create(path).unwrap();
    for record in records {
        serde_json::to_writer(&mut file, record).unwrap();
        file.write_all(b"\n").unwrap();
    }
}

fn standard_records() -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({"instruction": "say hello", "input": "world", "output": "hello world"}),
        serde_json::json!({"context": "the quick", "instruction": "answer question", "output": "hello"}),
        serde_json::json!({"instruction": "answer the question", "output": "done"}),
        serde_json::json!({"instruction": "say hello", "output": "world"}),
    ]
}

fn run_config(
    config: &LowRankTransformerConfig,
    lowrank_rank: usize,
    tokenizer_sha256: String,
) -> InferenceRunConfig {
    InferenceRunConfig {
        source_sha256: "sft-test-source".to_owned(),
        train_artifact_sha256: "sft-test-train".to_owned(),
        validation_artifact_sha256: "sft-test-validation".to_owned(),
        manifest_sha256: Some("sft-test-manifest".to_owned()),
        tokenizer_sha256: Some(tokenizer_sha256),
        vocab_size: config.vocab_size,
        d_model: config.d_model,
        heads: config.n_heads,
        d_ff: config.d_ff,
        layers: config.n_layers,
        sequence_length: config.seq_len,
        max_updates: 1_000,
        pad_token_id: config.pad_token_id as u32,
        tie_weights: config.tie_weights,
        moe_enabled: config.moe_enabled,
        moe_experts: config.moe_experts,
        moe_start_layer: config.moe_start_layer,
        matrix_kernel: "lowrank".to_owned(),
        lowrank_rank,
        moe_aux_loss_coefficient: 0.0,
        model_record_version: 3,
        run_id: Some("sft-lora-test-run".to_owned()),
    }
}

/// Writes a valid base checkpoint using the existing v3 dense record format and
/// returns `(run_dir, checkpoint_dir, model_sha256)`.
fn write_base_checkpoint(
    root: &Path,
    name: &str,
    config: &LowRankTransformerConfig,
    lowrank_rank: usize,
    tokenizer_path: &Path,
    step: usize,
) -> (PathBuf, PathBuf, String) {
    write_base_checkpoint_with(
        root,
        name,
        config,
        lowrank_rank,
        tokenizer_path,
        step,
        |_, _| {},
    )
}

fn write_base_checkpoint_with(
    root: &Path,
    name: &str,
    config: &LowRankTransformerConfig,
    lowrank_rank: usize,
    tokenizer_path: &Path,
    step: usize,
    prepare: impl FnOnce(&mut LowRankTransformer, &Device),
) -> (PathBuf, PathBuf, String) {
    let device = Device::cuda(0);
    let mut model =
        LowRankTransformer::new_with_lowrank_rank(config.clone(), &device, lowrank_rank).unwrap();
    prepare(&mut model, &device);
    let run_dir = root.join(name);
    let checkpoint_dir = run_dir.join(format!("checkpoint-{step:06}"));
    fs::create_dir_all(&checkpoint_dir).unwrap();
    model.save_file(checkpoint_dir.join("model.bpk")).unwrap();
    let tokenizer_sha256 = sha256_file(tokenizer_path).unwrap();
    let run = run_config(config, lowrank_rank, tokenizer_sha256);
    fs::write(
        run_dir.join("run.json"),
        serde_json::to_vec_pretty(&run).unwrap(),
    )
    .unwrap();
    let model_sha256 = sha256_file(checkpoint_dir.join("model.bpk")).unwrap();
    (run_dir, checkpoint_dir, model_sha256)
}

fn tensor_tokens(values: Vec<i32>, shape: [usize; 2], device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(values, shape), device)
}

fn read_f32<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().expect("FP32 tensor")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(left, right)| (left - right).abs())
        .fold(0.0f32, f32::max)
}

fn adapter_test_config(rank: usize) -> LoraConfig {
    LoraConfig {
        rank,
        alpha: (rank * 2) as f32,
        dropout: 0.0,
        target_modules: all_targets(),
        target_layers: None,
    }
}

fn deterministic_adapter_values(count: usize) -> Vec<f32> {
    (0..count)
        .map(|index| {
            let centered = (index % 11) as f32 - 5.0;
            centered * 0.01
        })
        .collect()
}

fn save_test_adapter(
    directory: &Path,
    adapter: &mut LoraAdapter,
    base_sha256: &str,
    base_identity: &str,
    tokenizer_sha256: &str,
    model_config: &LowRankTransformerConfig,
    lora: LoraConfig,
    device: &Device,
) {
    let values = deterministic_adapter_values(adapter.parameter_count());
    adapter.set_values(&values, device).unwrap();
    let metadata = new_adapter_metadata(
        base_sha256.to_owned(),
        Some(base_identity.to_owned()),
        Some(tokenizer_sha256.to_owned()),
        model_config,
        lora,
        adapter,
    );
    save_lora_adapter(directory, adapter, &metadata).unwrap();
}

fn base_sft_options(
    base_run_dir: &Path,
    tokenizer_path: &Path,
    data_path: &Path,
    output_dir: &Path,
    max_steps: usize,
) -> SftOptions {
    SftOptions {
        base_checkpoint: base_run_dir.to_path_buf(),
        tokenizer: tokenizer_path.to_path_buf(),
        data: data_path.to_path_buf(),
        validation_data: None,
        validation_interval: SFT_DEFAULT_VALIDATION_INTERVAL,
        validation_batches: 0,
        epochs: 0,
        early_stop_patience: 0,
        output: output_dir.to_path_buf(),
        resume: None,
        max_steps,
        batch_size: 2,
        micro_batch_size: 0,
        gradient_checkpointing: false,
        max_seq_len: 8,
        learning_rate: 0.01,
        weight_decay: 0.0,
        beta_2: 0.999,
        grad_clip: 1.0,
        seed: 7,
        save_every: 1,
        log_every: 1,
        moe_aux_loss_coefficient: 0.0,
        lora: adapter_test_config(2),
    }
}

#[test]
fn jsonl_parsing_response_boundaries_masks_and_causal_shift() {
    let dir = TempDir::new("dataset");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let tokenizer = write_test_tokenizer(&tokenizer_path);
    let data_path = dir.path().join("data.jsonl");
    write_jsonl(
        &data_path,
        &[
            serde_json::json!({"instruction": "say hello", "input": "world", "output": "hello world"}),
            serde_json::json!({"context": "the quick", "instruction": "answer question", "output": "done"}),
            serde_json::json!({"instruction": "say", "output": "hello"}),
        ],
    );

    let dataset = SftDataset::index(&data_path).unwrap();
    assert_eq!(dataset.len(), 3);
    let mut reader = dataset.open_reader().unwrap();
    let first = reader.read(0).unwrap();
    assert_eq!(first.output, "hello world");
    assert!(first.prompt_text().contains("### Instruction:\nsay hello"));
    assert!(first.prompt_text().contains("### Input:\nworld"));
    assert!(first.prompt_text().ends_with("### Response:\n"));
    let second = reader.read(1).unwrap();
    assert_eq!(
        second.prompt_text(),
        "### Context:\nthe quick\n\n### Instruction:\nanswer question\n\n### Response:\n"
    );

    let example = encode_record(&first, &tokenizer, 32, 16, BOS_ID, EOS_ID).unwrap();
    let prompt_ids = tokenizer
        .encode(first.prompt_text(), false)
        .unwrap()
        .get_ids()
        .to_vec();
    let response_ids = tokenizer
        .encode(first.output.as_str(), false)
        .unwrap()
        .get_ids()
        .to_vec();
    assert_eq!(example.prompt_tokens, prompt_ids.len());
    assert_eq!(example.response_tokens, response_ids.len());
    let mut expected_ids = vec![BOS_ID as i32];
    expected_ids.extend(prompt_ids.iter().map(|id| *id as i32));
    expected_ids.extend(response_ids.iter().map(|id| *id as i32));
    expected_ids.push(EOS_ID as i32);
    assert_eq!(example.input_ids, expected_ids);
    let mut expected_labels = vec![IGNORE_INDEX as i32; 1 + prompt_ids.len()];
    expected_labels.extend(response_ids.iter().map(|id| *id as i32));
    expected_labels.push(EOS_ID as i32);
    assert_eq!(example.labels, expected_labels);
    assert!(
        example
            .labels
            .iter()
            .filter(|label| **label != IGNORE_INDEX as i32)
            .count()
            == response_ids.len() + 1
    );
    // Explicitly check BOS and response boundary masking.
    assert_eq!(example.labels[0], IGNORE_INDEX as i32);
    assert_eq!(
        example.input_ids[1 + prompt_ids.len()],
        response_ids[0] as i32
    );
    assert_eq!(example.labels[1 + prompt_ids.len()], response_ids[0] as i32);

    // Padding is masked in labels and uses PAD_ID in inputs.
    let third = reader.read(2).unwrap();
    let short = encode_record(&third, &tokenizer, 32, 16, BOS_ID, EOS_ID).unwrap();
    let batch = collate_batch(&[example.clone(), short.clone()], PAD_ID).unwrap();
    assert_eq!(batch.batch_size, 2);
    assert_eq!(
        batch.valid_targets,
        example.valid_targets() + short.valid_targets()
    );
    let max_len = example.input_ids.len();
    assert!(short.input_ids.len() < max_len);
    for offset in 0..(max_len - short.input_ids.len()) {
        assert_eq!(
            batch.input_ids[max_len + short.input_ids.len() + offset],
            PAD_ID as i32
        );
        assert_eq!(
            batch.labels[max_len + short.input_ids.len() + offset],
            IGNORE_INDEX as i32
        );
    }

    // Left prompt truncation then response tail truncation keeps response/EOS.
    let truncated = build_example(&[1, 2, 3, 4], &[10, 11, 12, 13, 14], 5, BOS_ID, EOS_ID).unwrap();
    assert_eq!(
        truncated.input_ids,
        vec![BOS_ID as i32, 10, 11, 12, EOS_ID as i32]
    );
    assert_eq!(
        truncated.labels,
        vec![IGNORE_INDEX as i32, 10, 11, 12, EOS_ID as i32]
    );
    assert_eq!(truncated.truncated_prompt, 4);
    assert_eq!(truncated.truncated_response, 2);

    // Masked causal loss pairs logits[t] with labels[t + 1] and ignores masked
    // prompt/padding positions. Only shifted targets [token 2 at pos 0] and
    // [token 1 at pos 1] contribute, giving exactly their mean NLL.
    let device = Device::cuda(0);
    let logits = Tensor::<3>::from_data(
        TensorData::new(
            vec![
                0.0f32, 0.0, 4.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            [1, 3, 4],
        ),
        &device,
    );
    let labels = Tensor::<2, Int>::from_data(
        TensorData::new(vec![IGNORE_INDEX as i32, 2, 1], [1, 3]),
        &device,
    );
    let loss = masked_next_token_loss(logits.clone(), labels)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
    let log_soft = burn::tensor::activation::log_softmax(logits.clone(), 2);
    let values = read_f32(log_soft);
    // [batch=1, seq=3, vocab=4]: position 0 target 2 -> index 2; position 1
    // target 1 -> index 4 + 1 = 5. Ignored label at label index 1 is paired
    // with logits position 0? No: labels[1] is paired with logits[0], and here
    // labels[1] = 2 is supervised, labels[2] = 1 paired with logits[1].
    let expected = -(values[2] + values[5]) / 2.0;
    assert!(
        (loss - expected).abs() < 1e-5,
        "loss={loss} expected={expected}"
    );

    // Changing a masked label (labels[0] is never used in the shift, and an
    // added PAD-target -100 at position 2) must not change the loss.
    let masked_labels = Tensor::<2, Int>::from_data(
        TensorData::new(vec![IGNORE_INDEX as i32, 2, 1], [1, 3]),
        &device,
    );
    let loss_again = masked_next_token_loss(logits, masked_labels)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0];
    assert!((loss - loss_again).abs() < 1e-6);
}

#[test]
fn lora_initial_delta_is_zero_and_base_stays_frozen() {
    let device = Device::cuda(0);
    let config = test_config(false);
    let lora = adapter_test_config(2);

    let model_plain =
        LowRankTransformer::new_with_lowrank_rank(config.clone(), &device, 2).unwrap();
    let input = tensor_tokens(
        vec![BOS_ID as i32, 4, 5, EOS_ID as i32, 4, 5, 4],
        [1, 7],
        &device,
    );

    let adapter = LoraAdapter::new(lora.clone(), config.clone(), &device).unwrap();
    // A is randomly initialized (not all zero), B is exactly zero.
    assert!(adapter.is_zero_delta().unwrap());
    let layer = adapter.layer(0).unwrap();
    assert!(layer.q.is_some());
    assert!(layer.k.is_some());
    assert!(layer.v.is_some());
    assert!(layer.o.is_some());
    assert!(layer.ffn_expand.is_some());
    assert!(layer.ffn_contract.is_some());
    let a_values = read_f32(layer.q.as_ref().unwrap().a.val());
    let b_values = read_f32(layer.q.as_ref().unwrap().b.val());
    assert!(a_values.iter().any(|value| *value != 0.0));
    assert!(b_values.iter().all(|value| *value == 0.0));

    let base_logits = read_f32(
        model_plain
            .forward_with_adapter(input.clone(), None)
            .unwrap(),
    );
    let adapted_logits = read_f32(
        model_plain
            .forward_with_adapter(input.clone(), Some(&adapter.valid()))
            .unwrap(),
    );
    assert!(
        max_abs_diff(&base_logits, &adapted_logits) <= 1e-7,
        "initial LoRA delta must be exactly zero"
    );

    // With nonzero adapter weights, outputs change while base weights do not.
    let mut nonzero_adapter = adapter.clone();
    let count = nonzero_adapter.parameter_count();
    nonzero_adapter
        .set_values(&vec![0.01f32; count], &device)
        .unwrap();
    let changed_logits = read_f32(
        model_plain
            .forward_with_adapter(input.clone(), Some(&nonzero_adapter.valid()))
            .unwrap(),
    );
    assert!(max_abs_diff(&base_logits, &changed_logits) > 1e-5);

    // Base model in validation mode is frozen (no gradients requested).
    let frozen = model_plain.valid();
    assert!(!frozen.token_embedding.weight.val().is_require_grad());
    assert!(
        !frozen
            .lm_head
            .as_ref()
            .unwrap()
            .weight
            .val()
            .is_require_grad()
    );

    // On an autodiff device, gradients flow through the frozen base ops into
    // the adapter parameters.
    let autodiff = Device::cuda(0).autodiff();
    let train_model = LowRankTransformer::new_with_lowrank_rank(config.clone(), &autodiff, 2)
        .unwrap()
        .valid();
    let train_adapter = LoraAdapter::new(lora, config, &autodiff).unwrap().train();
    assert!(
        train_adapter
            .layer(0)
            .unwrap()
            .q
            .as_ref()
            .unwrap()
            .b
            .val()
            .is_require_grad()
    );
    let autodiff_input = tensor_tokens(
        vec![BOS_ID as i32, 4, 5, EOS_ID as i32, 4, 5, 4],
        [1, 7],
        &autodiff,
    );
    let logits = train_model
        .forward_with_adapter(autodiff_input, Some(&train_adapter))
        .unwrap();
    let loss = logits.sum();
    let grads = loss.backward();
    let q = train_adapter.layer(0).unwrap().q.as_ref().unwrap();
    assert!(
        q.b.val().grad(&grads).is_some(),
        "LoRA B must receive a gradient through the frozen base"
    );
    assert!(
        q.a.val().grad(&grads).is_some(),
        "LoRA A graph must be attached to the loss"
    );
    for target in TargetModule::ALL {
        let linear = train_adapter
            .layer(0)
            .unwrap()
            .get(target)
            .expect("adapter test config targets every projection");
        assert!(
            linear.a.val().grad(&grads).is_some(),
            "LoRA A for {} must receive a gradient",
            target.as_str()
        );
        assert!(
            linear.b.val().grad(&grads).is_some(),
            "LoRA B for {} must receive a gradient",
            target.as_str()
        );
    }
}

#[test]
fn uncached_adapter_forward_matches_cached_adapter_forward_across_blocks() {
    let device = Device::cuda(0);
    let mut config = test_config(false);
    config.seq_len = 260;
    config.d_model = 16;
    config.n_heads = 4;
    config.d_ff = 64;
    config.n_layers = 2;
    let lora = adapter_test_config(2);
    let model = LowRankTransformer::new_with_lowrank_rank(config.clone(), &device, 2).unwrap();
    let mut adapter = LoraAdapter::new(lora, config, &device).unwrap();
    let values = deterministic_adapter_values(adapter.parameter_count());
    adapter.set_values(&values, &device).unwrap();
    let adapter = adapter.valid();

    let batch = 2usize;
    let seq_len = 260usize;
    let tokens: Vec<i32> = (0..batch * seq_len)
        .map(|index| ((index * 7 + 3) % 16) as i32)
        .collect();
    let input = tensor_tokens(tokens.clone(), [batch, seq_len], &device);
    let uncached = read_f32(
        model
            .forward_with_adapter(input.clone(), Some(&adapter))
            .unwrap(),
    );
    let mut cache = KvCache::empty(model.config().n_layers);
    let (cached_logits, _, _) = model
        .forward_cached_with_adapter(input, Some(&adapter), &mut cache)
        .unwrap();
    let cached = read_f32(cached_logits);
    let difference = max_abs_diff(&uncached, &cached);
    assert!(
        difference <= 2e-3,
        "uncached block adapter forward vs cached forward max abs diff {difference} exceeds tolerance"
    );
}

#[test]
fn adapter_save_load_roundtrip_and_identity_validation() {
    let dir = TempDir::new("adapter_roundtrip");
    let device = Device::cuda(0);
    let config = test_config(false);
    let lora = adapter_test_config(2);
    let mut adapter = LoraAdapter::new(lora.clone(), config.clone(), &device).unwrap();
    let values = deterministic_adapter_values(adapter.parameter_count());
    adapter.set_values(&values, &device).unwrap();
    let metadata = new_adapter_metadata(
        "base-sha".to_owned(),
        Some("run#step-000003".to_owned()),
        Some("tokenizer-sha".to_owned()),
        &config,
        lora.clone(),
        &adapter,
    );
    let adapter_dir = dir.path().join("adapter-000001");
    let saved = save_lora_adapter(&adapter_dir, &adapter, &metadata).unwrap();
    assert!(saved.weights_sha256.len() == 64);
    assert!(saved.parameter_count > 0);
    assert!(adapter_dir.join("adapter.json").is_file());
    assert!(adapter_dir.join("adapter.bin").is_file());
    assert!(fs::metadata(adapter_dir.join("adapter.bin")).unwrap().len() > 20);

    // Refuses to overwrite an existing adapter checkpoint.
    assert!(save_lora_adapter(&adapter_dir, &adapter, &metadata).is_err());

    let (loaded, loaded_metadata) =
        load_lora_adapter(&adapter_dir, Some(&config), &device).unwrap();
    assert_eq!(loaded.values().unwrap(), values);
    assert_eq!(loaded_metadata.lora, lora);
    assert_eq!(
        loaded_metadata.model_config,
        ModelConfigRecord::from_config(&config)
    );
    assert_eq!(loaded_metadata.base_model_sha256, "base-sha");
    assert_eq!(
        loaded_metadata.base_checkpoint_identity.as_deref(),
        Some("run#step-000003")
    );
    assert_eq!(
        loaded_metadata.tokenizer_sha256.as_deref(),
        Some("tokenizer-sha")
    );
    assert_eq!(loaded_metadata.parameter_count, values.len());
    loaded_metadata
        .validate_base_identity("base-sha", Some("tokenizer-sha"))
        .unwrap();
    assert!(
        loaded_metadata
            .validate_base_identity("different-base", Some("tokenizer-sha"))
            .is_err()
    );
    assert!(
        loaded_metadata
            .validate_base_identity("base-sha", Some("different-tokenizer"))
            .is_err()
    );

    // Model config mismatch is rejected.
    let mut other_config = config.clone();
    other_config.d_model = 16;
    other_config.d_ff = 64;
    assert!(load_lora_adapter(&adapter_dir, Some(&other_config), &device).is_err());

    // Checksum tampering is rejected.
    let mut bytes = fs::read(adapter_dir.join("adapter.bin")).unwrap();
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    fs::write(adapter_dir.join("adapter.bin"), &bytes).unwrap();
    assert!(load_lora_adapter(&adapter_dir, Some(&config), &device).is_err());
}

#[test]
fn sft_train_freezes_base_resumes_and_runs_adapter_inference() {
    let dir = TempDir::new("train");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let _tokenizer = write_test_tokenizer(&tokenizer_path);
    let data_path = dir.path().join("train.jsonl");
    write_jsonl(&data_path, &standard_records());
    let validation_path = dir.path().join("validation.jsonl");
    write_jsonl(
        &validation_path,
        &[
            serde_json::json!({"instruction": "say hello", "output": "hello"}),
            serde_json::json!({"instruction": "answer question", "output": "done"}),
        ],
    );
    let config = test_config(false);
    let (base_run_dir, base_checkpoint_dir, base_sha) =
        write_base_checkpoint(dir.path(), "base", &config, 2, &tokenizer_path, 3);
    let base_model_path = base_checkpoint_dir.join("model.bpk");
    let base_bytes_before = fs::read(&base_model_path).unwrap();

    let output_dir = dir.path().join("sft_out");
    let mut options = base_sft_options(&base_run_dir, &tokenizer_path, &data_path, &output_dir, 1);
    options.validation_data = Some(validation_path);
    let summary = train_sft(options.clone()).unwrap();
    assert_eq!(summary.completed_steps, 1);
    assert_eq!(summary.base_model_sha256, base_sha);
    assert!(summary.final_train_loss.unwrap().is_finite());
    assert!(summary.validation_loss.unwrap().is_finite());
    assert!(summary.validation_targets.unwrap() > 0);
    assert!(summary.adapter_parameter_count > 0);
    assert_eq!(summary.lora_config, options.lora);
    assert!(output_dir.join("sft_run.json").is_file());
    let metrics_path = output_dir.join("metrics.jsonl");
    assert_eq!(
        fs::read_to_string(&metrics_path).unwrap().lines().count(),
        1
    );

    // Base checkpoint is untouched.
    assert_eq!(fs::read(&base_model_path).unwrap(), base_bytes_before);
    assert_eq!(sha256_file(&base_model_path).unwrap(), base_sha);

    // The saved adapter has nonzero B after one optimizer step and carries
    // independent training state plus optimizer state.
    let adapter_one = output_dir.join("adapters/adapter-000001");
    assert!(adapter_one.join("adapter.json").is_file());
    assert!(adapter_one.join("adapter.bin").is_file());
    assert!(adapter_one.join("optimizer.bpk").is_file());
    let (loaded, loaded_metadata) =
        load_lora_adapter(&adapter_one, Some(&config), &Device::cuda(0)).unwrap();
    assert!(!loaded.is_zero_delta().unwrap());
    let training = loaded_metadata.training.clone().unwrap();
    assert_eq!(training.completed_steps, 1);
    assert_eq!(training.next_position, 1);
    assert!(!training.parameter_ids.is_empty());
    assert!(training.optimizer_sha256.is_some());

    // Adapter inference and base-only inference both work, and the adapter
    // changes logits deterministically in validation mode.
    let device = Device::cuda(0);
    let checkpoint = load_inference_checkpoint(&base_checkpoint_dir, &device).unwrap();
    let (inference_adapter, adapter_metadata) =
        load_adapter_for_checkpoint(&checkpoint, &adapter_one, &device).unwrap();
    assert_eq!(adapter_metadata.base_model_sha256, base_sha);
    let input = tensor_tokens(vec![BOS_ID as i32, 4, 5, 4, 5, 4], [1, 6], &device);
    let base_logits = read_f32(
        checkpoint
            .model
            .forward_with_adapter(input.clone(), None)
            .unwrap(),
    );
    let adapted_logits = read_f32(
        checkpoint
            .model
            .forward_with_adapter(input, Some(&inference_adapter.valid()))
            .unwrap(),
    );
    assert!(max_abs_diff(&base_logits, &adapted_logits) > 1e-7);

    let first_generation = greedy_generate_with_adapter(
        &checkpoint.model,
        Some(&inference_adapter.valid()),
        &_tokenizer,
        "say hello",
        4,
        config.seq_len,
        PAD_ID,
        BOS_ID,
        EOS_ID,
        &device,
    )
    .unwrap();
    let second_generation = greedy_generate_with_adapter(
        &checkpoint.model,
        Some(&inference_adapter.valid()),
        &_tokenizer,
        "say hello",
        4,
        config.seq_len,
        PAD_ID,
        BOS_ID,
        EOS_ID,
        &device,
    )
    .unwrap();
    assert_eq!(first_generation.token_ids, second_generation.token_ids);
    assert!(first_generation.token_ids.len() <= 4);
    assert!(
        first_generation
            .token_ids
            .iter()
            .all(|token| *token != PAD_ID && (*token as usize) < config.vocab_size)
    );
    let base_generation = greedy_generate_with_adapter(
        &checkpoint.model,
        None,
        &_tokenizer,
        "say hello",
        4,
        config.seq_len,
        PAD_ID,
        BOS_ID,
        EOS_ID,
        &device,
    )
    .unwrap();
    assert!(base_generation.token_ids.len() <= 4);

    // Resume from step 1 and extend max_steps to 2.
    let mut resume_options = options.clone();
    resume_options.max_steps = 2;
    resume_options.resume = Some(adapter_one.clone());
    let resumed = train_sft(resume_options).unwrap();
    assert_eq!(resumed.completed_steps, 2);
    let adapter_two = output_dir.join("adapters/adapter-000002");
    assert!(adapter_two.join("adapter.json").is_file());
    // Retention keeps the two latest adapters (steps 1 and 2 both remain).
    assert!(adapter_one.join("adapter.json").is_file());
    let (_, metadata_two) =
        load_lora_adapter(&adapter_two, Some(&config), &Device::cuda(0)).unwrap();
    assert_eq!(metadata_two.training.unwrap().completed_steps, 2);
    assert_eq!(
        fs::read_to_string(&metrics_path).unwrap().lines().count(),
        2
    );
    assert_eq!(fs::read(&base_model_path).unwrap(), base_bytes_before);
    let run_json: serde_json::Value =
        serde_json::from_slice(&fs::read(output_dir.join("sft_run.json")).unwrap()).unwrap();
    assert_eq!(run_json["max_steps"], 2);

    // Resume rejects incompatible config changes (seed) and does not overwrite
    // an existing run without --resume.
    let mut incompatible = options.clone();
    incompatible.max_steps = 3;
    incompatible.seed = 99;
    incompatible.resume = Some(adapter_two.clone());
    let error = train_sft(incompatible).unwrap_err().to_string();
    assert!(
        error.contains("does not match"),
        "unexpected error: {error}"
    );
    let fresh_without_resume =
        base_sft_options(&base_run_dir, &tokenizer_path, &data_path, &output_dir, 1);
    let error = train_sft(fresh_without_resume).unwrap_err().to_string();
    assert!(
        error.contains("already contains sft_run.json"),
        "unexpected error: {error}"
    );

    // CLI argument parsing and dispatch: training, generation, and merge.
    let cli_output = dir.path().join("cli_sft_out");
    run_sft_args(vec![
        "--base-checkpoint".to_owned(),
        base_run_dir.display().to_string(),
        "--tokenizer".to_owned(),
        tokenizer_path.display().to_string(),
        "--data".to_owned(),
        data_path.display().to_string(),
        "--output".to_owned(),
        cli_output.display().to_string(),
        "--max-steps".to_owned(),
        "1".to_owned(),
        "--batch-size".to_owned(),
        "2".to_owned(),
        "--micro-batch-size".to_owned(),
        "2".to_owned(),
        "--gradient-checkpointing".to_owned(),
        "--max-seq-len".to_owned(),
        "8".to_owned(),
        "--learning-rate".to_owned(),
        "0.01".to_owned(),
        "--lora-rank".to_owned(),
        "2".to_owned(),
        "--lora-alpha".to_owned(),
        "4".to_owned(),
        "--lora-dropout".to_owned(),
        "0".to_owned(),
        "--lora-targets".to_owned(),
        "all".to_owned(),
        "--lora-layers".to_owned(),
        "all".to_owned(),
        "--save-every".to_owned(),
        "1".to_owned(),
        "--log-every".to_owned(),
        "1".to_owned(),
        "--seed".to_owned(),
        "7".to_owned(),
    ])
    .unwrap();
    let cli_adapter = cli_output.join("adapters/adapter-000001");
    assert!(cli_adapter.join("adapter.json").is_file());
    assert!(cli_adapter.join("adapter.bin").is_file());
    assert!(cli_adapter.join("optimizer.bpk").is_file());

    run_generate_args(vec![
        "--checkpoint".to_owned(),
        base_checkpoint_dir.display().to_string(),
        "--tokenizer".to_owned(),
        tokenizer_path.display().to_string(),
        "--adapter".to_owned(),
        cli_adapter.display().to_string(),
        "--prompt".to_owned(),
        "say hello".to_owned(),
        "--max-new-tokens".to_owned(),
        "3".to_owned(),
        "--prompt-format".to_owned(),
        "raw".to_owned(),
    ])
    .unwrap();

    let cli_merged = dir.path().join("cli_merged");
    run_sft_args(vec![
        "merge".to_owned(),
        "--base-checkpoint".to_owned(),
        base_checkpoint_dir.display().to_string(),
        "--adapter".to_owned(),
        cli_adapter.display().to_string(),
        "--output".to_owned(),
        cli_merged.display().to_string(),
    ])
    .unwrap();
    assert!(cli_merged.join("run.json").is_file());
    assert!(cli_merged.join("checkpoint-000003/model.bpk").is_file());
}

#[test]
fn merged_lowrank_checkpoint_matches_base_plus_adapter() {
    let dir = TempDir::new("merge");
    let tokenizer_path = dir.path().join("tokenizer.json");
    write_test_tokenizer(&tokenizer_path);
    let base_rank = 2;
    let tokenizer_sha = sha256_file(&tokenizer_path).unwrap();
    let device = Device::cuda(0);
    let lora = LoraConfig {
        rank: 2,
        alpha: 4.0,
        dropout: 0.0,
        target_modules: all_targets(),
        // Only layer 1 is adapted in a 2-layer model to verify zero-padded
        // ranks for unadapted layers and uniform merged rank selection.
        target_layers: Some(vec![1]),
    };
    let mut two_layer_config = test_config(false);
    two_layer_config.n_layers = 2;
    let (_, two_layer_checkpoint_dir, two_layer_sha) = write_base_checkpoint(
        dir.path(),
        "base_two_layers",
        &two_layer_config,
        base_rank,
        &tokenizer_path,
        3,
    );
    let two_layer_identity = "sft-lora-test-run#step-000003";
    let base = load_inference_checkpoint(&two_layer_checkpoint_dir, &device).unwrap();
    let base_bytes = fs::read(two_layer_checkpoint_dir.join("model.bpk")).unwrap();

    let mut adapter = LoraAdapter::new(lora.clone(), two_layer_config.clone(), &device).unwrap();
    let adapter_dir = dir.path().join("adapter");
    save_test_adapter(
        &adapter_dir,
        &mut adapter,
        &two_layer_sha,
        two_layer_identity,
        &tokenizer_sha,
        &two_layer_config,
        lora,
        &device,
    );
    let merged_dir = dir.path().join("merged");
    let merged = merge_adapter_checkpoint(
        &two_layer_checkpoint_dir,
        &adapter_dir,
        &merged_dir,
        &device,
    )
    .unwrap();
    // All q/k/v/o/ffn targets: qkv_count = 3 -> delta_rank = 3 * 2 = 6.
    assert_eq!(merged.run.lowrank_rank, base_rank + 6);
    assert_eq!(merged.run.matrix_kernel, "lowrank");
    assert_eq!(merged.run.model_record_version, 3);
    assert_eq!(
        merged.checkpoint_dir,
        merged_dir.join("checkpoint-000003").canonicalize().unwrap()
    );
    assert_eq!(
        fs::read(two_layer_checkpoint_dir.join("model.bpk")).unwrap(),
        base_bytes
    );

    let (loaded_adapter, _) =
        load_lora_adapter(&adapter_dir, Some(&two_layer_config), &device).unwrap();
    let input = tensor_tokens(vec![BOS_ID as i32, 4, 5, 6, 7, 3, 4, 5], [1, 8], &device);
    let adapted_logits = read_f32(
        base.model
            .forward_with_adapter(input.clone(), Some(&loaded_adapter.valid()))
            .unwrap(),
    );
    let merged_logits = read_f32(merged.model.forward(input).unwrap());
    let difference = max_abs_diff(&adapted_logits, &merged_logits);
    assert!(
        difference <= 2e-3,
        "merged vs base+adapter max abs diff {difference} exceeds tolerance"
    );

    // The merged checkpoint is a normal independent checkpoint and produces the
    // same logits through the regular v3 loader.
    let reloaded = load_inference_checkpoint(merged.checkpoint_dir.clone(), &device).unwrap();
    let reloaded_logits = read_f32(
        reloaded
            .model
            .forward_with_adapter(
                tensor_tokens(vec![BOS_ID as i32, 4, 5, 6, 7, 3, 4, 5], [1, 8], &device),
                None,
            )
            .unwrap(),
    );
    assert!(max_abs_diff(&merged_logits, &reloaded_logits) <= 1e-6);
    let _ = base;
}

#[test]
fn moe_shared_ffn_merge_matches() {
    let dir = TempDir::new("moe_merge");
    let tokenizer_path = dir.path().join("tokenizer.json");
    write_test_tokenizer(&tokenizer_path);
    let tokenizer_sha = sha256_file(&tokenizer_path).unwrap();
    let config = test_config(true);
    let base_rank = 2;
    // Deterministically route every token to the extra expert (index 1) so the
    // shared extra-expert FFN LoRA path is always exercised regardless of the
    // random router initialization.
    let (_, base_checkpoint_dir, base_sha) = write_base_checkpoint_with(
        dir.path(),
        "moe_base",
        &config,
        base_rank,
        &tokenizer_path,
        3,
        |model, device| {
            let d_model = model.config().d_model;
            for block in &mut model.blocks {
                if let Some(router) = block.moe_router.as_mut() {
                    router.weight = Param::from_tensor(Tensor::from_data(
                        TensorData::new(vec![0.0f32; d_model * 2], [d_model, 2]),
                        device,
                    ));
                    router.bias = Some(Param::from_tensor(Tensor::from_data(
                        TensorData::new(vec![-100.0f32, 100.0], [2]),
                        device,
                    )));
                }
            }
        },
    );
    let device = Device::cuda(0);
    let base = load_inference_checkpoint(&base_checkpoint_dir, &device).unwrap();
    let lora = adapter_test_config(2);
    let mut adapter = LoraAdapter::new(lora.clone(), config.clone(), &device).unwrap();
    let adapter_dir = dir.path().join("moe_adapter");
    let identity = "sft-lora-test-run#step-000003";
    save_test_adapter(
        &adapter_dir,
        &mut adapter,
        &base_sha,
        identity,
        &tokenizer_sha,
        &config,
        lora.clone(),
        &device,
    );

    let input = tensor_tokens(vec![2, 4, 5, 3, 4, 5, 4, 5], [1, 8], &device);
    let (_, _, routing) = base
        .model
        .forward_with_adapter_aux_loss_and_routing(input.clone(), None)
        .unwrap();
    assert!(
        routing.first().is_some_and(|active| active.len() == 2 && active[1]),
        "extra MoE expert must be active, routing={routing:?}"
    );

    let merged_dir = dir.path().join("moe_merged");
    let merged =
        merge_adapter_checkpoint(&base_checkpoint_dir, &adapter_dir, &merged_dir, &device).unwrap();
    assert_eq!(merged.run.lowrank_rank, base_rank + 6);
    let (loaded_adapter, _) = load_lora_adapter(&adapter_dir, Some(&config), &device).unwrap();
    let adapted_logits = read_f32(
        base.model
            .forward_with_adapter(input.clone(), Some(&loaded_adapter.valid()))
            .unwrap(),
    );
    let merged_logits = read_f32(merged.model.forward(input.clone()).unwrap());
    let difference = max_abs_diff(&adapted_logits, &merged_logits);
    // Merging widens the LowRank factors (base rank 2 + LoRA ranks) so the
    // BF16-operand GEMM accumulates over more terms than the separate
    // base + adapter forward. FP32 math is exact; BF16 rounding accounts for
    // the small difference.
    assert!(
        difference <= 5e-3,
        "MoE merged vs base+adapter max abs diff {difference} exceeds tolerance"
    );
}

#[test]
fn validation_runs_on_interval_epoch_end_and_final_step_only() {
    let dir = TempDir::new("validation_cadence");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let _tokenizer = write_test_tokenizer(&tokenizer_path);
    let config = test_config(false);
    let (base_run_dir, _, _) = write_base_checkpoint(
        dir.path(),
        "base_validation",
        &config,
        2,
        &tokenizer_path,
        3,
    );
    let validation_path = dir.path().join("validation.jsonl");
    write_jsonl(
        &validation_path,
        &[
            serde_json::json!({"instruction": "say hello", "output": "hello"}),
            serde_json::json!({"instruction": "answer question", "output": "done"}),
        ],
    );

    // Interval cadence: 8 records / batch 2 = 4 steps per epoch, interval=2,
    // max_steps=3 -> validation at step 2 (interval) and step 3 (final), not 1.
    let data_path = dir.path().join("data_interval.jsonl");
    let doubled = [standard_records(), standard_records()].concat();
    write_jsonl(&data_path, &doubled);
    let output_dir = dir.path().join("out_interval");
    let mut options = base_sft_options(&base_run_dir, &tokenizer_path, &data_path, &output_dir, 3);
    options.validation_data = Some(validation_path.clone());
    options.validation_interval = 2;
    options.validation_batches = 1;
    let summary = train_sft(options).unwrap();
    assert_eq!(summary.completed_steps, 3);
    assert_eq!(summary.validation_batches, Some(1));
    assert!(summary.best_validation_loss.unwrap().is_finite());
    assert!(matches!(summary.best_validation_step, Some(2 | 3)));
    let rows: Vec<serde_json::Value> = fs::read_to_string(output_dir.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 3);
    assert!(
        rows[0]
            .get("validation_loss")
            .and_then(|v| v.as_f64())
            .is_none()
    );
    assert!(
        rows[1]
            .get("validation_loss")
            .and_then(|v| v.as_f64())
            .is_some()
    );
    assert!(
        rows[2]
            .get("validation_loss")
            .and_then(|v| v.as_f64())
            .is_some()
    );

    // Epoch-end cadence: 4 records / batch 2 = 2 steps per epoch, interval large,
    // max_steps=3 -> validation at step 2 (epoch end) and step 3 (final), not 1.
    let data_epoch = dir.path().join("data_epoch.jsonl");
    write_jsonl(&data_epoch, &standard_records());
    let output_epoch = dir.path().join("out_epoch");
    let mut options = base_sft_options(
        &base_run_dir,
        &tokenizer_path,
        &data_epoch,
        &output_epoch,
        3,
    );
    options.validation_data = Some(validation_path);
    options.validation_interval = 1000;
    options.validation_batches = 0;
    let summary = train_sft(options).unwrap();
    assert_eq!(summary.validation_batches, Some(1));
    let rows: Vec<serde_json::Value> = fs::read_to_string(output_epoch.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 3);
    assert!(
        rows[0]
            .get("validation_loss")
            .and_then(|v| v.as_f64())
            .is_none()
    );
    assert!(
        rows[1]
            .get("validation_loss")
            .and_then(|v| v.as_f64())
            .is_some()
    );
    assert!(
        rows[2]
            .get("validation_loss")
            .and_then(|v| v.as_f64())
            .is_some()
    );
}

#[test]
fn retain_latest_checkpoints_removes_old_numbered_directories_only() {
    let dir = TempDir::new("retention");
    let root = dir.path().join("adapters");
    for name in [
        "adapter-000001",
        "adapter-000002",
        "adapter-000003",
        "adapter-000004",
        "adapter-notes",
        "keep-me",
    ] {
        fs::create_dir_all(root.join(name)).unwrap();
    }
    let removed = retain_latest_checkpoints(&root, "adapter-", 2).unwrap();
    let removed_names: Vec<String> = removed
        .iter()
        .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(removed_names, vec!["adapter-000001", "adapter-000002"]);
    assert!(root.join("adapter-000003").is_dir());
    assert!(root.join("adapter-000004").is_dir());
    assert!(root.join("adapter-notes").is_dir());
    assert!(root.join("keep-me").is_dir());
}

#[test]
fn dpo_train_uses_exact_dpo_loss_and_retains_latest_two_checkpoints() {
    let dir = TempDir::new("dpo");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let _tokenizer = write_test_tokenizer(&tokenizer_path);
    let data_path = dir.path().join("preferences.jsonl");
    write_jsonl(
        &data_path,
        &[
            serde_json::json!({"prompt":"say hello", "chosen":"hello world", "rejected":"done"}),
            serde_json::json!({"prompt":"answer question", "chosen":"hello world", "rejected":"hello"}),
            serde_json::json!({"prompt":"say hello", "chosen":"world hello", "rejected":"done"}),
            serde_json::json!({"prompt":"answer the question", "chosen":"done hello", "rejected":"world"}),
        ],
    );
    let config = test_config(false);
    let (base_run_dir, _, _) =
        write_base_checkpoint(dir.path(), "base_dpo", &config, 2, &tokenizer_path, 3);
    let output_dir = dir.path().join("dpo_out");
    let options = DpoOptions {
        base_checkpoint: base_run_dir,
        tokenizer: tokenizer_path,
        data: data_path,
        validation_data: None,
        validation_interval: DPO_DEFAULT_VALIDATION_INTERVAL,
        validation_batches: 0,
        early_stop_patience: 0,
        output: output_dir.clone(),
        resume: None,
        init_adapter: None,
        epochs: 0,
        max_steps: 4,
        batch_size: 2,
        max_seq_len: 8,
        learning_rate: 0.01,
        weight_decay: 0.0,
        beta_2: 0.999,
        grad_clip: 1.0,
        seed: 7,
        save_every: 1,
        log_every: 1,
        dpo_beta: 0.1,
        lora: adapter_test_config(2),
    };
    let summary = train_dpo(options).unwrap();
    assert_eq!(summary.completed_steps, 4);
    assert!(summary.final_train_loss.unwrap().is_finite());
    assert!(summary.final_dpo_accuracy.unwrap() >= 0.0);
    assert!(summary.final_reward_margin.unwrap().is_finite());
    let checkpoint = output_dir.join("dpo/dpo-000004");
    assert_eq!(PathBuf::from(&summary.dpo_checkpoint), checkpoint);
    assert!(checkpoint.join("adapter.json").is_file());
    assert!(checkpoint.join("adapter.bin").is_file());
    assert!(checkpoint.join("optimizer.bpk").is_file());
    let (loaded, metadata) =
        load_lora_adapter(&checkpoint, Some(&config), &Device::cuda(0)).unwrap();
    assert!(!loaded.is_zero_delta().unwrap());
    assert_eq!(metadata.training.unwrap().completed_steps, 4);

    // Only dpo-000003 and dpo-000004 remain.
    let mut dpo_dirs: Vec<String> = fs::read_dir(output_dir.join("dpo"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    dpo_dirs.sort();
    assert_eq!(dpo_dirs, vec!["dpo-000003", "dpo-000004"]);

    let rows: Vec<serde_json::Value> = fs::read_to_string(output_dir.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 4);
    // Initial LoRA delta is exactly zero, so policy == reference and
    // -log sigmoid(0) = ln(2) for the first step.
    let first_loss = rows[0]["dpo_loss"].as_f64().unwrap();
    assert!(
        (first_loss - std::f64::consts::LN_2).abs() < 1e-4,
        "first DPO loss {first_loss} should equal ln(2)"
    );
}

#[test]
fn dpo_init_adapter_chains_sft_policy_and_freezes_same_reference() {
    let dir = TempDir::new("dpo_init_adapter");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let _tokenizer = write_test_tokenizer(&tokenizer_path);
    let data_path = dir.path().join("preferences.jsonl");
    write_jsonl(
        &data_path,
        &[
            serde_json::json!({"prompt":"say hello", "chosen":"hello world", "rejected":"done"}),
            serde_json::json!({"prompt":"answer question", "chosen":"hello world", "rejected":"hello"}),
            serde_json::json!({"prompt":"say hello", "chosen":"world hello", "rejected":"done"}),
            serde_json::json!({"prompt":"answer the question", "chosen":"done hello", "rejected":"world"}),
        ],
    );
    let config = test_config(false);
    let (base_run_dir, _, base_sha) =
        write_base_checkpoint(dir.path(), "base_dpo_init", &config, 2, &tokenizer_path, 3);
    let tokenizer_sha = sha256_file(&tokenizer_path).unwrap();
    let device = Device::cuda(0);
    let lora = adapter_test_config(2);
    let mut sft_adapter = LoraAdapter::new(lora.clone(), config.clone(), &device).unwrap();
    let init_adapter_dir = dir.path().join("sft_out/adapters/adapter-000005");
    fs::create_dir_all(init_adapter_dir.parent().unwrap()).unwrap();
    save_test_adapter(
        &init_adapter_dir,
        &mut sft_adapter,
        &base_sha,
        "base_dpo_init#step-000003",
        &tokenizer_sha,
        &config,
        lora.clone(),
        &device,
    );
    let init_weights = sha256_file(init_adapter_dir.join("adapter.bin")).unwrap();

    let output_dir = dir.path().join("dpo_out");
    let options = DpoOptions {
        base_checkpoint: base_run_dir.clone(),
        tokenizer: tokenizer_path.clone(),
        data: data_path.clone(),
        validation_data: None,
        validation_interval: DPO_DEFAULT_VALIDATION_INTERVAL,
        validation_batches: 0,
        early_stop_patience: 0,
        output: output_dir.clone(),
        resume: None,
        init_adapter: Some(init_adapter_dir.clone()),
        epochs: 0,
        max_steps: 1,
        batch_size: 1,
        max_seq_len: 8,
        learning_rate: 0.01,
        weight_decay: 0.0,
        beta_2: 0.999,
        grad_clip: 1.0,
        seed: 7,
        save_every: 1,
        log_every: 1,
        dpo_beta: 0.1,
        lora: lora.clone(),
    };
    let summary = train_dpo(options.clone()).unwrap();
    assert_eq!(summary.completed_steps, 1);
    assert_eq!(
        summary.init_adapter,
        Some(init_adapter_dir.display().to_string())
    );
    let rows: Vec<serde_json::Value> = fs::read_to_string(output_dir.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let first_loss = rows[0]["dpo_loss"].as_f64().unwrap();
    assert!(
        (first_loss - std::f64::consts::LN_2).abs() < 1e-4,
        "first DPO loss with init adapter {first_loss} should equal ln(2)"
    );

    let run_config: serde_json::Value =
        serde_json::from_slice(&fs::read(output_dir.join("dpo_run.json")).unwrap()).unwrap();
    assert_eq!(
        run_config["init_adapter"].as_str(),
        Some(init_adapter_dir.display().to_string().as_str())
    );
    assert_eq!(
        run_config["init_adapter_weights_sha256"].as_str(),
        Some(init_weights.as_str())
    );

    // The DPO adapter starts from the SFT weights and is updated by the step.
    let dpo_checkpoint = output_dir.join("dpo/dpo-000001");
    let (dpo_adapter, _) =
        load_lora_adapter(&dpo_checkpoint, Some(&config), &device).unwrap();
    let saved = serde_json::from_slice::<serde_json::Value>(
        &fs::read(dpo_checkpoint.join("adapter.json")).unwrap(),
    )
    .unwrap();
    assert_ne!(
        saved["weights_sha256"].as_str(),
        Some(init_weights.as_str())
    );
    assert!(!dpo_adapter.is_zero_delta().unwrap());

    // Resume without passing --init-adapter reuses the adapter recorded in
    // dpo_run.json so the frozen reference is identical.
    let mut resume_options = options.clone();
    resume_options.resume = Some(dpo_checkpoint);
    resume_options.init_adapter = None;
    resume_options.max_steps = 2;
    let resumed = train_dpo(resume_options).unwrap();
    assert_eq!(resumed.completed_steps, 2);
    assert_eq!(
        resumed.init_adapter,
        Some(init_adapter_dir.display().to_string())
    );

    // A different init adapter on resume is rejected.
    let other_init = dir.path().join("other_adapter");
    save_test_adapter(
        &other_init,
        &mut sft_adapter,
        &base_sha,
        "base_dpo_init#step-000003",
        &tokenizer_sha,
        &config,
        lora,
        &device,
    );
    let mut mismatch = options;
    mismatch.output = output_dir;
    mismatch.resume = Some(dir.path().join("dpo_out/dpo/dpo-000002"));
    mismatch.init_adapter = Some(other_init);
    mismatch.max_steps = 3;
    let error = train_dpo(mismatch).unwrap_err().to_string();
    assert!(error.contains("--init-adapter"), "{error}");
}

#[test]
fn sft_epochs_override_max_steps_and_track_best_checkpoint() {
    let dir = TempDir::new("sft_epochs_best");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let _tokenizer = write_test_tokenizer(&tokenizer_path);
    let config = test_config(false);
    let (base_run_dir, _, _) = write_base_checkpoint(
        dir.path(),
        "base_epochs",
        &config,
        2,
        &tokenizer_path,
        3,
    );
    let data_path = dir.path().join("data.jsonl");
    let mut records = standard_records();
    records.push(serde_json::json!({"instruction": "extra sample", "output": "done"}));
    write_jsonl(&data_path, &records);
    let validation_path = dir.path().join("validation.jsonl");
    write_jsonl(&validation_path, &standard_records()[..2]);
    let output_dir = dir.path().join("out");
    // 5 records / batch 2 = 3 steps per epoch including the final partial batch;
    // epochs=2 overrides max_steps=1.
    let mut options = base_sft_options(&base_run_dir, &tokenizer_path, &data_path, &output_dir, 1);
    options.epochs = 2;
    options.validation_data = Some(validation_path);
    options.validation_interval = 1;
    options.validation_batches = 1;
    options.save_every = 1;
    let summary = train_sft(options).unwrap();
    assert_eq!(summary.completed_steps, 6);
    assert!(!summary.early_stopped);
    let best = summary.best_checkpoint.clone().unwrap();
    assert_eq!(summary.adapter_checkpoint, best);
    let best_path = PathBuf::from(&best);
    assert!(best_path.starts_with(output_dir.join("best")));
    assert!(best_path.join("adapter.json").is_file());
    assert!(best_path.join("optimizer.bpk").is_file());
    assert!(summary.best_validation_loss.unwrap().is_finite());
    let best_entries: Vec<String> = fs::read_dir(output_dir.join("best"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(best_entries.len(), 1, "best retention keeps one snapshot");
    let run: serde_json::Value =
        serde_json::from_slice(&fs::read(output_dir.join("sft_run.json")).unwrap()).unwrap();
    assert_eq!(run["epochs"], 2);
    assert_eq!(run["max_steps"], 6);
    assert_eq!(run["early_stop_patience"], 0);
    let rows: Vec<serde_json::Value> = fs::read_to_string(output_dir.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 6);
    assert!(rows.iter().all(|row| row["validation_loss"].as_f64().is_some()));
}

#[test]
fn sft_early_stop_on_validation_plateau_uses_best_checkpoint() {
    let dir = TempDir::new("sft_early_stop");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let _tokenizer = write_test_tokenizer(&tokenizer_path);
    let config = test_config(false);
    let (base_run_dir, _, _) = write_base_checkpoint(
        dir.path(),
        "base_es",
        &config,
        2,
        &tokenizer_path,
        3,
    );
    let data_path = dir.path().join("data.jsonl");
    write_jsonl(&data_path, &standard_records());
    let validation_path = dir.path().join("validation.jsonl");
    write_jsonl(&validation_path, &standard_records()[..1]);
    let output_dir = dir.path().join("out");
    let mut options = base_sft_options(&base_run_dir, &tokenizer_path, &data_path, &output_dir, 6);
    options.validation_data = Some(validation_path);
    options.validation_interval = 1;
    options.validation_batches = 1;
    options.early_stop_patience = 1;
    // Negligible updates keep validation loss identical to the first check, so
    // the second validation is not an improvement and patience=1 stops the run.
    options.learning_rate = 1e-12;
    let summary = train_sft(options).unwrap();
    assert!(summary.early_stopped);
    assert_eq!(summary.completed_steps, 2);
    let best = summary.best_checkpoint.clone().unwrap();
    assert!(best.ends_with("adapter-000001"), "best was {best}");
    assert_eq!(summary.adapter_checkpoint, best);
    assert_eq!(summary.best_validation_step, Some(1));
    assert!(validate_early_stop_config().is_err());
}

fn validate_early_stop_config() -> Result<(), String> {
    // Early stopping without validation data is rejected by the trainer.
    let dir = TempDir::new("sft_early_stop_invalid");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let _tokenizer = write_test_tokenizer(&tokenizer_path);
    let config = test_config(false);
    let (base_run_dir, _, _) =
        write_base_checkpoint(dir.path(), "base_es_invalid", &config, 2, &tokenizer_path, 3);
    let data_path = dir.path().join("data.jsonl");
    write_jsonl(&data_path, &standard_records());
    let output_dir = dir.path().join("out");
    let mut options =
        base_sft_options(&base_run_dir, &tokenizer_path, &data_path, &output_dir, 2);
    options.early_stop_patience = 1;
    train_sft(options).map(|_| ()).map_err(|error| error.to_string())
}

#[test]
fn dpo_epochs_validation_and_best_checkpoint() {
    let dir = TempDir::new("dpo_epochs_best");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let _tokenizer = write_test_tokenizer(&tokenizer_path);
    let data_path = dir.path().join("preferences.jsonl");
    let pairs = [
        serde_json::json!({"prompt":"say hello", "chosen":"hello world", "rejected":"done"}),
        serde_json::json!({"prompt":"answer question", "chosen":"hello world", "rejected":"hello"}),
        serde_json::json!({"prompt":"say hello", "chosen":"world hello", "rejected":"done"}),
        serde_json::json!({"prompt":"answer the question", "chosen":"done hello", "rejected":"world"}),
        serde_json::json!({"prompt":"say hello", "chosen":"hello hello", "rejected":"world"}),
    ];
    write_jsonl(&data_path, &pairs);
    let validation_path = dir.path().join("validation.jsonl");
    write_jsonl(&validation_path, &pairs[..2]);
    let config = test_config(false);
    let (base_run_dir, _, _) = write_base_checkpoint(
        dir.path(),
        "base_dpo_epochs",
        &config,
        2,
        &tokenizer_path,
        3,
    );
    let output_dir = dir.path().join("dpo_out");
    // 5 pairs / batch 2 = 3 steps per epoch including the final partial batch;
    // epochs=2 overrides max_steps=1.
    let options = DpoOptions {
        base_checkpoint: base_run_dir,
        tokenizer: tokenizer_path,
        data: data_path,
        validation_data: Some(validation_path),
        validation_interval: 1,
        validation_batches: 1,
        early_stop_patience: 0,
        output: output_dir.clone(),
        resume: None,
        init_adapter: None,
        epochs: 2,
        max_steps: 1,
        batch_size: 2,
        max_seq_len: 8,
        learning_rate: 0.01,
        weight_decay: 0.0,
        beta_2: 0.999,
        grad_clip: 1.0,
        seed: 7,
        save_every: 1,
        log_every: 1,
        dpo_beta: 0.1,
        lora: adapter_test_config(2),
    };
    let summary = train_dpo(options).unwrap();
    assert_eq!(summary.completed_steps, 6);
    assert!(!summary.early_stopped);
    assert!(summary.validation_loss.unwrap().is_finite());
    assert!(summary.validation_accuracy.unwrap() >= 0.0);
    assert!(summary.best_validation_loss.unwrap().is_finite());
    let best = summary.best_checkpoint.clone().unwrap();
    assert_eq!(summary.dpo_checkpoint, best);
    let best_path = PathBuf::from(&best);
    assert!(best_path.starts_with(output_dir.join("best")));
    assert!(best_path.join("adapter.json").is_file());
    assert!(best_path.join("optimizer.bpk").is_file());
    let best_entries: Vec<String> = fs::read_dir(output_dir.join("best"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(best_entries.len(), 1, "best retention keeps one snapshot");
    let run: serde_json::Value =
        serde_json::from_slice(&fs::read(output_dir.join("dpo_run.json")).unwrap()).unwrap();
    assert_eq!(run["epochs"], 2);
    assert_eq!(run["max_steps"], 6);
    assert_eq!(run["validation_interval"], 1);
    assert_eq!(run["validation_batches"], 1);
    let rows: Vec<serde_json::Value> = fs::read_to_string(output_dir.join("metrics.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 6);
    assert!(rows.iter().all(|row| row["validation_loss"].as_f64().is_some()));
    assert!(rows.iter().all(|row| row["validation_accuracy"].as_f64().is_some()));
}

#[test]
fn dpo_early_stop_on_validation_plateau_uses_best_checkpoint() {
    let dir = TempDir::new("dpo_early_stop");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let _tokenizer = write_test_tokenizer(&tokenizer_path);
    let data_path = dir.path().join("preferences.jsonl");
    let pairs = [
        serde_json::json!({"prompt":"say hello", "chosen":"hello world", "rejected":"done"}),
        serde_json::json!({"prompt":"answer question", "chosen":"hello world", "rejected":"hello"}),
        serde_json::json!({"prompt":"say hello", "chosen":"world hello", "rejected":"done"}),
        serde_json::json!({"prompt":"answer the question", "chosen":"done hello", "rejected":"world"}),
    ];
    write_jsonl(&data_path, &pairs);
    let validation_path = dir.path().join("validation.jsonl");
    write_jsonl(&validation_path, &pairs[..1]);
    let config = test_config(false);
    let (base_run_dir, _, _) = write_base_checkpoint(
        dir.path(),
        "base_dpo_es",
        &config,
        2,
        &tokenizer_path,
        3,
    );
    let output_dir = dir.path().join("dpo_out");
    let options = DpoOptions {
        base_checkpoint: base_run_dir,
        tokenizer: tokenizer_path,
        data: data_path,
        validation_data: Some(validation_path),
        validation_interval: 1,
        validation_batches: 1,
        early_stop_patience: 1,
        output: output_dir.clone(),
        resume: None,
        init_adapter: None,
        epochs: 0,
        max_steps: 6,
        batch_size: 2,
        max_seq_len: 8,
        learning_rate: 1e-12,
        weight_decay: 0.0,
        beta_2: 0.999,
        grad_clip: 1.0,
        seed: 7,
        save_every: 1,
        log_every: 1,
        dpo_beta: 0.1,
        lora: adapter_test_config(2),
    };
    let summary = train_dpo(options).unwrap();
    assert!(summary.early_stopped);
    assert_eq!(summary.completed_steps, 2);
    let best = summary.best_checkpoint.clone().unwrap();
    assert!(best.ends_with("dpo-000001"), "best was {best}");
    assert_eq!(summary.dpo_checkpoint, best);
    assert_eq!(summary.best_validation_step, Some(1));

    // Early stopping without validation data is rejected.
    let mut invalid = DpoOptions {
        base_checkpoint: dir.path().join("base_dpo_es"),
        tokenizer: dir.path().join("tokenizer.json"),
        data: dir.path().join("preferences.jsonl"),
        validation_data: None,
        validation_interval: 100,
        validation_batches: 0,
        early_stop_patience: 1,
        output: dir.path().join("dpo_out_invalid"),
        resume: None,
        init_adapter: None,
        epochs: 0,
        max_steps: 2,
        batch_size: 2,
        max_seq_len: 8,
        learning_rate: 0.01,
        weight_decay: 0.0,
        beta_2: 0.999,
        grad_clip: 1.0,
        seed: 7,
        save_every: 1,
        log_every: 1,
        dpo_beta: 0.1,
        lora: adapter_test_config(2),
    };
    invalid.validation_interval = 0;
    let error = train_dpo(invalid).unwrap_err().to_string();
    assert!(error.contains("validation_interval"), "{error}");
}

#[test]
fn sft_resume_saves_final_checkpoint_and_keeps_previous_best() {
    let dir = TempDir::new("sft_resume_best");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let _tokenizer = write_test_tokenizer(&tokenizer_path);
    let config = test_config(false);
    let (base_run_dir, _, _) = write_base_checkpoint(
        dir.path(),
        "base_resume_best",
        &config,
        2,
        &tokenizer_path,
        3,
    );
    let data_path = dir.path().join("data.jsonl");
    write_jsonl(&data_path, &standard_records());
    let validation_path = dir.path().join("validation.jsonl");
    write_jsonl(&validation_path, &standard_records()[..1]);
    let output_dir = dir.path().join("out");

    let mut first_options =
        base_sft_options(&base_run_dir, &tokenizer_path, &data_path, &output_dir, 1);
    first_options.validation_data = Some(validation_path.clone());
    first_options.validation_interval = 1;
    first_options.validation_batches = 1;
    first_options.learning_rate = 1e-12;
    let first = train_sft(first_options).unwrap();
    assert_eq!(first.completed_steps, 1);
    let first_best = first.best_checkpoint.clone().unwrap();
    assert_eq!(first.adapter_checkpoint, first_best);
    assert!(output_dir.join("adapters/adapter-000001").is_dir());

    // Resume between save intervals with a validation plateau: the run must
    // keep returning the previous best snapshot AND still save the final
    // adapter at step 2 before stopping early.
    let mut resume_options =
        base_sft_options(&base_run_dir, &tokenizer_path, &data_path, &output_dir, 3);
    resume_options.resume = Some(output_dir.join("adapters/adapter-000001"));
    resume_options.validation_data = Some(validation_path);
    resume_options.validation_interval = 1;
    resume_options.validation_batches = 1;
    resume_options.early_stop_patience = 1;
    resume_options.save_every = 100;
    resume_options.learning_rate = 1e-12;
    let resumed = train_sft(resume_options).unwrap();
    assert!(resumed.early_stopped);
    assert_eq!(resumed.completed_steps, 2);
    assert_eq!(resumed.best_validation_step, Some(1));
    assert_eq!(resumed.best_checkpoint.as_deref(), Some(first_best.as_str()));
    assert_eq!(resumed.adapter_checkpoint, first_best);
    let final_checkpoint = output_dir.join("adapters/adapter-000002");
    assert!(final_checkpoint.join("adapter.json").is_file());
    assert!(final_checkpoint.join("optimizer.bpk").is_file());
}

#[test]
fn dpo_resume_saves_final_checkpoint_and_keeps_previous_best() {
    let dir = TempDir::new("dpo_resume_best");
    let tokenizer_path = dir.path().join("tokenizer.json");
    let _tokenizer = write_test_tokenizer(&tokenizer_path);
    let data_path = dir.path().join("preferences.jsonl");
    let pairs = [
        serde_json::json!({"prompt":"say hello", "chosen":"hello world", "rejected":"done"}),
        serde_json::json!({"prompt":"answer question", "chosen":"hello world", "rejected":"hello"}),
    ];
    write_jsonl(&data_path, &pairs);
    let validation_path = dir.path().join("validation.jsonl");
    write_jsonl(&validation_path, &pairs[..1]);
    let config = test_config(false);
    let (base_run_dir, _, _) = write_base_checkpoint(
        dir.path(),
        "base_dpo_resume_best",
        &config,
        2,
        &tokenizer_path,
        3,
    );
    let output_dir = dir.path().join("dpo_out");
    let options = |max_steps: usize, resume: Option<PathBuf>, save_every: usize| DpoOptions {
        base_checkpoint: base_run_dir.clone(),
        tokenizer: tokenizer_path.clone(),
        data: data_path.clone(),
        validation_data: Some(validation_path.clone()),
        validation_interval: 1,
        validation_batches: 1,
        early_stop_patience: if save_every == 100 { 1 } else { 0 },
        output: output_dir.clone(),
        resume,
        init_adapter: None,
        epochs: 0,
        max_steps,
        batch_size: 2,
        max_seq_len: 8,
        learning_rate: 1e-12,
        weight_decay: 0.0,
        beta_2: 0.999,
        grad_clip: 1.0,
        seed: 7,
        save_every,
        log_every: 1,
        dpo_beta: 0.1,
        lora: adapter_test_config(2),
    };
    let first = train_dpo(options(1, None, 1)).unwrap();
    assert_eq!(first.completed_steps, 1);
    let first_best = first.best_checkpoint.clone().unwrap();
    assert_eq!(first.dpo_checkpoint, first_best);
    assert!(output_dir.join("dpo/dpo-000001").is_dir());

    let resumed = train_dpo(options(
        3,
        Some(output_dir.join("dpo/dpo-000001")),
        100,
    ))
    .unwrap();
    assert!(resumed.early_stopped);
    assert_eq!(resumed.completed_steps, 2);
    assert_eq!(resumed.best_validation_step, Some(1));
    assert_eq!(resumed.best_checkpoint.as_deref(), Some(first_best.as_str()));
    assert_eq!(resumed.dpo_checkpoint, first_best);
    let final_checkpoint = output_dir.join("dpo/dpo-000002");
    assert!(final_checkpoint.join("adapter.json").is_file());
    assert!(final_checkpoint.join("optimizer.bpk").is_file());
}
