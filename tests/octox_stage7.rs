use burn::prelude::*;
use octox::{
    data::wiki::{
        DatasetSplit, PrepareOptions, load_dataset, load_manifest, load_tokenizer,
        prepare_dataset,
    },
    models::{
        generation::greedy_generate,
        transformer::{OctonionTransformer, OctonionTransformerConfig},
    },
};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

static TEST_DATA_DIR: OnceLock<PathBuf> = OnceLock::new();

fn test_data_dir() -> &'static Path {
    TEST_DATA_DIR
        .get_or_init(|| {
            let root = std::env::temp_dir().join(format!(
                "octox-stage7-fixture-{}",
                std::process::id()
            ));
            let output_dir = root.join("wiki_en");
            std::fs::create_dir_all(&root).expect("create Stage 7 fixture directory");

            let source_path = root.join("fixture.txt");
            let mut source = String::new();
            for index in 0..16 {
                // Unique, sufficiently long documents keep the fixture deterministic
                // while exercising the real BPE/token-file/manifest pipeline.
                source.push_str(&format!(
                    "Document {index}: alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu.\\n"
                ));
            }
            std::fs::write(&source_path, source).expect("write Stage 7 fixture source");

            prepare_dataset(PrepareOptions {
                source_path,
                output_dir: output_dir.clone(),
                sequence_length: SEQUENCE_LENGTH,
                validation_documents: 4,
                split_seed: 20_260_326,
                vocabulary_size: 260,
                expected_document_count: Some(16),
            })
            .expect("prepare deterministic Stage 7 fixture");

            output_dir
        })
        .as_path()
}

const SEQUENCE_LENGTH: usize = 128;
const SEQUENCE_LENGTH: usize = 128;
const BATCH_SIZE: usize = 8;

fn tensor_values(tensor: Tensor<2, burn::tensor::Int>) -> Vec<i32> {
    tensor
        .try_into_data()
        .expect("copy batch for deterministic sampler test")
        .try_to_vec::<i32>()
        .expect("read batch token IDs")
}

#[test]
fn sampler_resume_position_matches_uninterrupted_batches_and_validation_order() {
    let device = Device::cuda(0);
    let (_, train) = load_dataset(test_data_dir(), DatasetSplit::Train).expect("load verified train data");
    let mut uninterrupted = train
        .batches_for_epoch(SEQUENCE_LENGTH, BATCH_SIZE, 7719, 3, &device)
        .expect("create epoch iterator");
    uninterrupted.next().expect("first batch");
    let expected_second = tensor_values(uninterrupted.next().expect("second batch"));

    let mut resumed = train
        .batches_for_epoch(SEQUENCE_LENGTH, BATCH_SIZE, 7719, 3, &device)
        .expect("recreate same epoch iterator");
    resumed.skip_batches(1).expect("restore batch position");
    let actual_second = tensor_values(resumed.next().expect("resumed second batch"));
    assert_eq!(expected_second, actual_second);

    let (_, validation) =
        load_dataset(test_data_dir(), DatasetSplit::Validation).expect("load verified validation data");
    let first_epoch_zero = validation
        .batches_for_epoch(SEQUENCE_LENGTH, BATCH_SIZE, 7719, 0, &device)
        .expect("validation epoch zero")
        .next()
        .expect("validation batch");
    let first_epoch_other = validation
        .batches_for_epoch(SEQUENCE_LENGTH, BATCH_SIZE, 7719, 9, &device)
        .expect("validation fixed ordering")
        .next()
        .expect("validation batch");
    assert_eq!(
        tensor_values(first_epoch_zero),
        tensor_values(first_epoch_other)
    );
}

#[test]
fn fixed_seed_produces_identical_first_1000_training_batches() {
    let (_, train) = load_dataset(test_data_dir(), DatasetSplit::Train).expect("load verified train data");
    let fingerprint = || {
        let device = Device::cuda(0);
        let mut epoch = 0;
        let mut batches = train
            .batches_for_epoch(SEQUENCE_LENGTH, BATCH_SIZE, 2_026_121_924, epoch, &device)
            .expect("create first training epoch");
        let mut hasher = Sha256::new();
        for _ in 0..1_000 {
            let batch = match batches.next() {
                Some(batch) => batch,
                None => {
                    epoch += 1;
                    batches = train
                        .batches_for_epoch(
                            SEQUENCE_LENGTH,
                            BATCH_SIZE,
                            2_026_121_924,
                            epoch,
                            &device,
                        )
                        .expect("create next training epoch");
                    batches.next().expect("next epoch is nonempty")
                }
            };
            for token in batch
                .into_data()
                .try_to_vec::<i32>()
                .expect("read CPU token batch")
            {
                hasher.update(token.to_le_bytes());
            }
        }
        format!("{:x}", hasher.finalize())
    };

    let first = fingerprint();
    let repeated = fingerprint();
    assert_eq!(first, repeated);
    println!("fixed-seed first-1000-batch SHA-256: {first}");
}

#[test]
fn greedy_generation_is_repeatable_and_never_emits_pad_or_eos() {
    let manifest = load_manifest(test_data_dir()).expect("load checked tokenizer manifest");
    let tokenizer = load_tokenizer(test_data_dir(), &manifest).expect("load exact dataset tokenizer");
    let device = Device::cuda(0);
    device.seed(87);
    let config = OctonionTransformerConfig {
        vocab_size: manifest.vocabulary_size,
        d_model: 16,
        n_heads: 2,
        seq_len: 32,
        d_ff: 64,
        n_layers: 1,
        pad_token_id: manifest.special_tokens.pad as usize,
        tie_weights: false,
        moe_enabled: false,
        moe_experts: 4,
        moe_start_layer: 0,
    };
    let model = OctonionTransformer::new(config, &device).expect("create inference model");
    let first = greedy_generate(
        &model,
        &tokenizer,
        "A deterministic generation prompt",
        4,
        32,
        manifest.special_tokens.pad,
        manifest.special_tokens.bos,
        manifest.special_tokens.eos,
        &device,
    )
    .expect("run greedy decoding");
    let repeated = greedy_generate(
        &model,
        &tokenizer,
        "A deterministic generation prompt",
        4,
        32,
        manifest.special_tokens.pad,
        manifest.special_tokens.bos,
        manifest.special_tokens.eos,
        &device,
    )
    .expect("repeat greedy decoding");

    assert_eq!(first.token_ids, repeated.token_ids);
    assert_eq!(first.text, repeated.text);
    assert!(first.token_ids.len() <= 4);
    assert!(
        first
            .token_ids
            .iter()
            .all(|token| *token != manifest.special_tokens.pad
                && *token != manifest.special_tokens.eos
                && (*token as usize) < manifest.vocabulary_size)
    );
}
