use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use burn::module::{Module, ModuleVisitor, Param};
use burn::prelude::*;
use burn::tensor::{Gradients, Int, TensorData};
use octox::data::wiki::{
    BOS_ID, BOS_TOKEN, DatasetSplit, EOS_ID, EOS_TOKEN, PAD_ID, PAD_TOKEN, PrepareOptions,
    SPLIT_SEED, TokenizedDataset, UNK_ID, UNK_TOKEN, load_dataset, load_manifest, load_tokenizer,
    prepare_dataset,
};
use octox::models::transformer::{LowRankTransformer, LowRankTransformerConfig};
use sha2::{Digest, Sha256};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("octox-wiki-data-test-{}-{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create test directory");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("remove this test's temporary directory");
    }
}

fn fixture_lines() -> Vec<String> {
    (0..10)
        .map(|index| {
            format!(
                "MiXeD-Case document {index} keeps <ref>markup</ref> and punctuation! \
                 repeated phrase alpha beta gamma delta epsilon zeta eta theta iota kappa."
            )
        })
        .collect()
}

fn write_fixture(directory: &Path, lines: &[String]) -> PathBuf {
    let path = directory.join("fixture.txt");
    let contents = format!("{}\n", lines.join("\n"));
    fs::write(&path, contents).expect("write fixture");
    path
}

fn fixture_options(source: PathBuf, output: PathBuf, documents: usize) -> PrepareOptions {
    PrepareOptions {
        source_path: source,
        output_dir: output,
        sequence_length: 8,
        validation_documents: 2,
        split_seed: SPLIT_SEED,
        vocabulary_size: 300,
        expected_document_count: Some(documents),
    }
}

fn read_i64(tensor: Tensor<2, Int>) -> Vec<i64> {
    tensor
        .into_data()
        .try_to_vec::<i32>()
        .expect("integer tensor")
        .into_iter()
        .map(i64::from)
        .collect()
}

fn read_f32<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().expect("FP32 tensor")
}

struct GradientFiniteCheck<'a> {
    gradients: &'a Gradients,
    parameter_count: usize,
    missing_count: usize,
    all_finite: bool,
}

impl ModuleVisitor for GradientFiniteCheck<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.parameter_count += 1;
        let Some(gradient) = param.val().grad(self.gradients) else {
            self.missing_count += 1;
            return;
        };
        self.all_finite &= read_f32(gradient).iter().all(|value| value.is_finite());
    }
}

#[test]
fn split_is_seeded_exact_and_duplicate_documents_never_cross() {
    let directory = TestDirectory::new();
    let mut lines = fixture_lines();
    lines[7] = lines[2].clone();
    let source = write_fixture(directory.path(), &lines);
    let first_output = directory.path().join("first");
    let second_output = directory.path().join("second");
    let first = prepare_dataset(fixture_options(source.clone(), first_output.clone(), 10))
        .expect("first preparation");
    let second = prepare_dataset(fixture_options(source, second_output.clone(), 10))
        .expect("repeat preparation");

    assert_eq!(first.train_document_count, 8);
    assert_eq!(first.validation_document_count, 2);
    assert_eq!(first.split_seed, SPLIT_SEED);
    assert_eq!(
        first.train_record_indices_sha256,
        second.train_record_indices_sha256
    );
    assert_eq!(
        first.validation_record_indices_sha256,
        second.validation_record_indices_sha256
    );
    assert_eq!(first.duplicate_groups, 1);
    assert_eq!(first.duplicate_extra_documents, 1);

    let (_, train) = load_dataset(first_output, DatasetSplit::Train).expect("load train");
    let (_, validation) =
        load_dataset(second_output, DatasetSplit::Validation).expect("load validation");
    let train_has_duplicate = train.source_record_indices().contains(&2);
    assert_eq!(
        train_has_duplicate,
        train.source_record_indices().contains(&7)
    );
    assert_eq!(
        validation.source_record_indices().contains(&2),
        validation.source_record_indices().contains(&7)
    );
    assert_ne!(
        train.source_record_indices().contains(&2),
        validation.source_record_indices().contains(&2)
    );
}

#[test]
fn tokenizer_round_trips_is_deterministic_and_keeps_special_ids() {
    let directory = TestDirectory::new();
    let lines = fixture_lines();
    let source = write_fixture(directory.path(), &lines);
    let first_output = directory.path().join("first");
    let second_output = directory.path().join("second");
    let first = prepare_dataset(fixture_options(source.clone(), first_output.clone(), 10))
        .expect("first preparation");
    let second = prepare_dataset(fixture_options(source, second_output.clone(), 10))
        .expect("second preparation");
    let first_tokenizer = load_tokenizer(&first_output, &first).expect("load first tokenizer");
    let second_tokenizer = load_tokenizer(&second_output, &second).expect("load second tokenizer");

    assert_eq!(first.vocabulary_size, 300);
    assert_eq!(
        first_tokenizer.get_vocab(true),
        second_tokenizer.get_vocab(true)
    );
    for (token, expected) in [
        (PAD_TOKEN, PAD_ID),
        (UNK_TOKEN, UNK_ID),
        (BOS_TOKEN, BOS_ID),
        (EOS_TOKEN, EOS_ID),
    ] {
        assert_eq!(first_tokenizer.token_to_id(token), Some(expected));
        assert_eq!(second_tokenizer.token_to_id(token), Some(expected));
    }
    assert_eq!(
        first_tokenizer
            .encode("MiXeD <ref>markup</ref>", false)
            .unwrap()
            .get_ids(),
        second_tokenizer
            .encode("MiXeD <ref>markup</ref>", false)
            .unwrap()
            .get_ids()
    );
}

#[test]
fn validation_only_text_does_not_enter_the_tokenizer_training_vocabulary() {
    let directory = TestDirectory::new();
    let mut lines = fixture_lines();
    lines[8] = "VALIDATIONONLYMARKER_987654321_QWERTYZXCVBNM".to_owned();
    let source = write_fixture(directory.path(), &lines);
    let output = directory.path().join("prepared");
    let manifest =
        prepare_dataset(fixture_options(source, output.clone(), 10)).expect("prepare fixture");
    let tokenizer = load_tokenizer(output, &manifest).expect("load tokenizer");
    let vocab = tokenizer.get_vocab(true);
    let (_, train) = load_dataset(directory.path().join("prepared"), DatasetSplit::Train)
        .expect("load train split");
    let (_, validation) = load_dataset(directory.path().join("prepared"), DatasetSplit::Validation)
        .expect("load validation split");
    assert!(!train.source_record_indices().contains(&8));
    assert!(validation.source_record_indices().contains(&8));
    assert!(
        !vocab.keys().any(|token| token.contains("987654321")),
        "validation-only strings influenced the BPE merges"
    );
}

#[test]
fn preprocessing_preserves_case_markup_and_reports_the_control_replacement() {
    let directory = TestDirectory::new();
    let mut lines = fixture_lines();
    lines[2] = "MiXeD <ref>KeepThisMarkup</ref> before\u{009D}after".to_owned();
    let source = write_fixture(directory.path(), &lines);
    let output = directory.path().join("prepared");
    let manifest =
        prepare_dataset(fixture_options(source, output.clone(), 10)).expect("prepare fixture");

    assert_eq!(manifest.control_replacements.len(), 1);
    assert_eq!(manifest.control_replacements[0].document_index, 2);
    assert_eq!(manifest.control_replacements[0].physical_line, 3);
    assert_eq!(manifest.control_replacements[0].from, "U+009D");
    assert_eq!(manifest.control_replacements[0].to, "U+0020 SPACE");
    assert_eq!(
        manifest.document_boundary_assumption,
        "Each physical LF-delimited record in the source file is one complete document."
    );

    let tokenizer = load_tokenizer(&output, &manifest).expect("load tokenizer");
    assert_eq!(tokenizer.get_vocab_size(true), 300);
    let (_, train) = load_dataset(&output, DatasetSplit::Train).expect("load train");
    let (_, validation) = load_dataset(&output, DatasetSplit::Validation).expect("load validation");
    let encoded = train
        .source_record_indices()
        .iter()
        .position(|index| *index == 2)
        .map(|position| train.document_tokens(position).unwrap())
        .or_else(|| {
            validation
                .source_record_indices()
                .iter()
                .position(|index| *index == 2)
                .map(|position| validation.document_tokens(position).unwrap())
        })
        .expect("replacement record is assigned to a split");
    let expected_content = tokenizer
        .encode("MiXeD <ref>KeepThisMarkup</ref> before after", false)
        .unwrap()
        .get_ids()
        .to_vec();
    assert_eq!(&encoded[1..encoded.len() - 1], expected_content);
}

#[test]
fn token_artifacts_are_little_endian_length_prefixed_and_checksummed() {
    let directory = TestDirectory::new();
    let source = write_fixture(directory.path(), &fixture_lines());
    let output = directory.path().join("prepared");
    let manifest =
        prepare_dataset(fixture_options(source, output.clone(), 10)).expect("prepare fixture");
    let train_path = output.join(&manifest.train.artifact_file);
    let bytes = fs::read(&train_path).expect("read token artifact");
    assert_eq!(&bytes[..8], b"OXTOK001");
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 1);
    assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 300);

    let payload_hash = Sha256::digest(&bytes[68..]);
    assert_eq!(&bytes[36..68], payload_hash.as_slice());
    let loaded_manifest = load_manifest(&output).expect("verify manifest checksum");
    assert_eq!(
        loaded_manifest.train.artifact_sha256,
        manifest.train.artifact_sha256
    );
    let (_, train) = load_dataset(output.clone(), DatasetSplit::Train).expect("load train");
    assert_eq!(train.document_count(), 8);

    let mut corrupt = bytes;
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0x01;
    fs::write(&train_path, corrupt).expect("corrupt only the fixture artifact");
    assert!(load_dataset(output, DatasetSplit::Train).is_err());
}

#[test]
fn sequence_windows_cover_short_and_partial_documents_without_crossing_boundaries() {
    let directory = TestDirectory::new();
    let lines = vec![
        "short doc".to_owned(),
        "this document is long enough to make more than one overlapping context window".to_owned(),
        "another isolated document".to_owned(),
        "last partial example for window behavior".to_owned(),
    ];
    let source = write_fixture(directory.path(), &lines);
    let output = directory.path().join("prepared");
    let mut options = fixture_options(source, output.clone(), 4);
    options.validation_documents = 1;
    let manifest = prepare_dataset(options).expect("prepare fixture");
    let (_, train) = load_dataset(output, DatasetSplit::Train).expect("load train");

    assert_eq!(manifest.windowing.sequence_length, 8);
    assert_eq!(manifest.windowing.stride, 7);
    assert!(manifest.windowing.document_local);
    for document_position in 0..train.document_count() {
        let tokens = train.document_tokens(document_position).unwrap();
        assert_eq!(tokens.first(), Some(&BOS_ID));
        assert_eq!(tokens.last(), Some(&EOS_ID));
        assert!(tokens.len() >= 2);
    }

    let windows = train
        .batches_for_epoch(8, 3, 0x1234, 0, &Device::cuda(0))
        .expect("construct batches")
        .flat_map(read_i64)
        .collect::<Vec<_>>();
    assert_eq!(windows.len() % 8, 0);
    assert!(windows.iter().all(|id| *id >= 0 && *id < 300));
}

#[test]
fn epoch_shuffling_is_repeatable_and_validation_order_is_fixed() {
    let directory = TestDirectory::new();
    let source = write_fixture(directory.path(), &fixture_lines());
    let output = directory.path().join("prepared");
    let manifest =
        prepare_dataset(fixture_options(source, output.clone(), 10)).expect("prepare fixture");
    let (_, train) = load_dataset(&output, DatasetSplit::Train).expect("load train");
    let (_, validation) = load_dataset(&output, DatasetSplit::Validation).expect("load validation");
    let device = Device::cuda(0);

    let collect = |dataset: &TokenizedDataset, epoch| {
        dataset
            .batches_for_epoch(8, 2, SPLIT_SEED, epoch, &device)
            .unwrap()
            .map(read_i64)
            .collect::<Vec<_>>()
    };
    assert_eq!(collect(&train, 2), collect(&train, 2));
    assert_ne!(collect(&train, 1), collect(&train, 2));
    assert_eq!(collect(&validation, 0), collect(&validation, 1));
    assert_eq!(manifest.train.document_count, 8);
}

#[test]
fn cuda_transformer_accepts_batches_from_the_real_tokenizer_loader() {
    let directory = TestDirectory::new();
    let source = write_fixture(directory.path(), &fixture_lines());
    let output = directory.path().join("prepared");
    let manifest =
        prepare_dataset(fixture_options(source, output.clone(), 10)).expect("prepare fixture");
    let (_, train) = load_dataset(output, DatasetSplit::Train).expect("load train");
    let device = Device::cuda(0);
    let sequence_length = 128;
    let tokens = train
        .batches_for_epoch(sequence_length, 2, SPLIT_SEED, 0, &device)
        .expect("create CUDA batches")
        .next()
        .expect("nonempty fixture batch");
    let token_ids = tokens
        .clone()
        .into_data()
        .try_to_vec::<i32>()
        .expect("integer token data");
    assert!(token_ids.iter().all(|id| (0..300).contains(id)));
    let pad_suffixes: Vec<usize> = token_ids
        .chunks_exact(sequence_length)
        .map(|row| row.iter().position(|id| *id == PAD_ID as i32).unwrap())
        .collect();
    assert!(pad_suffixes.iter().all(|start| *start >= 2));
    for (row, &start) in token_ids.chunks_exact(sequence_length).zip(&pad_suffixes) {
        assert!(row[start..].iter().all(|id| *id == PAD_ID as i32));
    }

    let mut config = LowRankTransformerConfig::debug();
    config.vocab_size = 300;
    config.seq_len = sequence_length;
    config.pad_token_id = PAD_ID as usize;
    let model = LowRankTransformer::new(config, &device)
        .expect("build CUDA model")
        .train();
    let logits = model.forward(tokens.clone()).expect("CUDA forward");
    assert_eq!(logits.dims(), [2, sequence_length, 300]);
    let loss = model
        .next_token_loss(logits.clone(), tokens.clone())
        .expect("shifted CUDA loss");
    let loss_values = read_f32(loss);
    assert!(loss_values.iter().all(|value| value.is_finite()));

    let mut changed_logits = read_f32(logits);
    for (row_index, &pad_start) in pad_suffixes.iter().enumerate() {
        for position in pad_start - 1..sequence_length - 1 {
            let start = (row_index * sequence_length + position) * 300;
            changed_logits[start..start + 300].fill(-1_000.0);
            changed_logits[start + 5] = 1_000.0;
        }
    }
    let changed_logits = Tensor::<3>::from_data(
        TensorData::new(changed_logits, [2, sequence_length, 300]),
        &device,
    );
    let changed_loss = model
        .next_token_loss(changed_logits, tokens)
        .expect("loss after changing padded targets");
    assert!(
        (read_f32(changed_loss)[0] - loss_values[0]).abs() < 1e-5,
        "padded targets changed the loss"
    );
    assert_eq!(manifest.vocabulary_size, 300);
}

#[test]
fn cuda_real_wikipedia_batch_full_vocabulary_forward_backward_and_validation() {
    const BATCH_SIZE: usize = 8;
    const SEQUENCE_LENGTH: usize = 128;
    const VOCABULARY_SIZE: usize = 8_192;
    const PAD_START: usize = 96;

    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/processed/wiki_en");
    let (manifest, train) = load_dataset(&data_dir, DatasetSplit::Train)
        .expect("load checksummed real training corpus");
    let (validation_manifest, validation) = load_dataset(&data_dir, DatasetSplit::Validation)
        .expect("load checksummed real validation corpus");
    assert_eq!(manifest.vocabulary_size, VOCABULARY_SIZE);
    assert_eq!(validation_manifest.source_sha256, manifest.source_sha256);
    assert_eq!(manifest.windowing.sequence_length, SEQUENCE_LENGTH);

    let device = Device::cuda(0).autodiff();
    device.seed(0x6c_2026_12_19);
    let mut train_batches = train
        .batches_for_epoch(SEQUENCE_LENGTH, BATCH_SIZE, SPLIT_SEED, 0, &device)
        .expect("construct deterministically shuffled train batches");
    let loaded_train = train_batches.next().expect("real train batch");
    assert_eq!(loaded_train.dims(), [BATCH_SIZE, SEQUENCE_LENGTH]);
    let loaded_values = loaded_train
        .into_data()
        .try_to_vec::<i32>()
        .expect("read test batch token IDs");
    assert!(
        loaded_values
            .iter()
            .all(|id| (0..VOCABULARY_SIZE as i32).contains(id))
    );

    let mut padded_values = loaded_values;
    padded_values[(BATCH_SIZE - 1) * SEQUENCE_LENGTH + PAD_START..BATCH_SIZE * SEQUENCE_LENGTH]
        .fill(PAD_ID as i32);
    let train_tokens = Tensor::<2, Int>::from_data(
        TensorData::new(padded_values, [BATCH_SIZE, SEQUENCE_LENGTH]),
        &device,
    );
    let mut config = LowRankTransformerConfig::small();
    config.vocab_size = VOCABULARY_SIZE;
    config.d_model = 128;
    config.n_heads = 4;
    config.seq_len = SEQUENCE_LENGTH;
    config.d_ff = 512;
    config.n_layers = 1;
    config.pad_token_id = PAD_ID as usize;
    config
        .validate()
        .expect("full vocabulary pilot model config");
    let model = LowRankTransformer::new(config, &device)
        .expect("build CUDA Transformer at full vocabulary")
        .train();

    let logits = model
        .forward(train_tokens.clone())
        .expect("forward real train batch");
    assert_eq!(
        logits.dims(),
        [BATCH_SIZE, SEQUENCE_LENGTH, VOCABULARY_SIZE]
    );
    assert!(
        read_f32(logits.clone())
            .iter()
            .all(|value| value.is_finite())
    );
    let loss = model
        .next_token_loss(logits.clone(), train_tokens.clone())
        .expect("shifted next-token loss");
    let loss_value = read_f32(loss.clone())[0];
    assert!(loss_value.is_finite());

    let mut changed_logits = read_f32(logits);
    let padded_row_start = (BATCH_SIZE - 1) * SEQUENCE_LENGTH;
    for prediction_position in PAD_START - 1..SEQUENCE_LENGTH - 1 {
        let start = (padded_row_start + prediction_position) * VOCABULARY_SIZE;
        changed_logits[start..start + VOCABULARY_SIZE].fill(-1_000.0);
        changed_logits[start + UNK_ID as usize] = 1_000.0;
    }
    let changed_logits = Tensor::<3>::from_data(
        TensorData::new(
            changed_logits,
            [BATCH_SIZE, SEQUENCE_LENGTH, VOCABULARY_SIZE],
        ),
        &device,
    );
    let changed_loss = model
        .next_token_loss(changed_logits, train_tokens.clone())
        .expect("loss after changing only PAD-target logits");
    assert!(
        (read_f32(changed_loss)[0] - loss_value).abs() < 1e-5,
        "PAD targets contributed to shifted cross entropy"
    );

    let gradients = loss.backward();
    let mut gradient_check = GradientFiniteCheck {
        gradients: &gradients,
        parameter_count: 0,
        missing_count: 0,
        all_finite: true,
    };
    model.visit(&mut gradient_check);
    // 2 embeddings + 1 block (2 norms + 4 LowRank A/B pairs = 10)
    // + final norm + untied lm_head = 14 parameters.
    assert_eq!(gradient_check.parameter_count, 14);
    assert_eq!(gradient_check.missing_count, 0);
    assert!(gradient_check.all_finite, "non-finite model gradient");

    let validation_batch = validation
        .batches_for_epoch(SEQUENCE_LENGTH, BATCH_SIZE, SPLIT_SEED, 0, &device)
        .expect("construct fixed-order validation batches")
        .next()
        .expect("real validation batch");
    assert_eq!(validation_batch.dims(), [BATCH_SIZE, SEQUENCE_LENGTH]);
    let validation_model = model.valid();
    let validation_logits = validation_model
        .forward(validation_batch.clone())
        .expect("forward real validation batch without optimizer update");
    let validation_loss = validation_model
        .next_token_loss(validation_logits, validation_batch)
        .expect("validation shifted loss");
    assert!(
        read_f32(validation_loss)
            .iter()
            .all(|value| value.is_finite())
    );
}
