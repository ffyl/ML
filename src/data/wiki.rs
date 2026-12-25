use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};

use burn::prelude::{Device, Tensor};
use burn::tensor::{Int, TensorData};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::models::bpe::{BPE, BpeTrainer};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::tokenizer::{
    OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, Trainer,
};
use tokenizers::{AddedToken, Tokenizer};

pub const TOKENIZER_VERSION: &str = "0.22.1";
pub const VOCAB_SIZE: usize = 8_192;
pub const TRAIN_DOCUMENTS: usize = 44_105;
pub const VALIDATION_DOCUMENTS: usize = 900;
pub const TOTAL_DOCUMENTS: usize = TRAIN_DOCUMENTS + VALIDATION_DOCUMENTS;
pub const SPLIT_SEED: u64 = 20_260_326;

pub const PAD_ID: u32 = 0;
pub const UNK_ID: u32 = 1;
pub const BOS_ID: u32 = 2;
pub const EOS_ID: u32 = 3;

pub const PAD_TOKEN: &str = "<|octox_pad|>";
pub const UNK_TOKEN: &str = "<|octox_unk|>";
pub const BOS_TOKEN: &str = "<|octox_bos|>";
pub const EOS_TOKEN: &str = "<|octox_eos|>";

const TOKEN_FILE_MAGIC: &[u8; 8] = b"OXTOK001";
const TOKEN_FILE_VERSION: u32 = 1;
const TOKEN_FILE_HEADER_BYTES: u64 = 68;
const SPLIT_ALGORITHM: &str = "SplitMix64 (specified constants) + Fisher-Yates; duplicate groups selected by deterministic subset sum";
const SHUFFLE_ALGORITHM: &str =
    "SplitMix64 (specified constants) + Fisher-Yates; seed mixed with epoch";

type DataResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Clone, Debug)]
pub struct PrepareOptions {
    pub source_path: PathBuf,
    pub output_dir: PathBuf,
    pub sequence_length: usize,
    pub validation_documents: usize,
    pub split_seed: u64,
    pub vocabulary_size: usize,
    pub expected_document_count: Option<usize>,
}

impl PrepareOptions {
    pub fn production(
        source_path: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
        sequence_length: usize,
    ) -> Self {
        Self {
            source_path: source_path.into(),
            output_dir: output_dir.into(),
            sequence_length,
            validation_documents: VALIDATION_DOCUMENTS,
            split_seed: SPLIT_SEED,
            vocabulary_size: VOCAB_SIZE,
            expected_document_count: Some(TOTAL_DOCUMENTS),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit {
    Train,
    Validation,
}

impl DatasetSplit {
    fn file_name(self) -> &'static str {
        match self {
            Self::Train => "train.u32",
            Self::Validation => "validation.u32",
        }
    }

    fn header_id(self) -> u32 {
        match self {
            Self::Train => 0,
            Self::Validation => 1,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ControlReplacement {
    pub document_index: usize,
    pub physical_line: usize,
    pub from: String,
    pub to: String,
    pub count: usize,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpecialTokenIds {
    pub pad: u32,
    pub unk: u32,
    pub bos: u32,
    pub eos: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitStats {
    pub document_count: usize,
    pub content_token_count: u64,
    pub total_token_count: u64,
    pub unknown_token_count: u64,
    pub unknown_token_rate: f64,
    pub average_content_tokens_per_document: f64,
    pub window_count: u64,
    pub padded_token_slots: u64,
    pub dropped_next_token_targets: u64,
    pub artifact_file: String,
    pub artifact_size_bytes: u64,
    pub artifact_sha256: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DatasetManifest {
    pub format_version: u32,
    pub source_file: String,
    pub source_size_bytes: u64,
    pub source_sha256: String,
    pub document_boundary_assumption: String,
    pub document_count: usize,
    pub preprocessing_rules: Vec<String>,
    pub control_replacements: Vec<ControlReplacement>,
    pub duplicate_groups: usize,
    pub duplicate_extra_documents: usize,
    pub split_algorithm: String,
    pub split_seed: u64,
    pub train_document_count: usize,
    pub validation_document_count: usize,
    pub train_record_indices_sha256: String,
    pub validation_record_indices_sha256: String,
    pub tokenizer_crate: String,
    pub tokenizer_version: String,
    pub tokenizer_model: String,
    pub pre_tokenizer: String,
    pub vocabulary_size: usize,
    pub special_tokens: SpecialTokenIds,
    pub special_token_strings: [String; 4],
    pub tokenizer_file: String,
    pub tokenizer_size_bytes: u64,
    pub tokenizer_sha256: String,
    pub train: SplitStats,
    pub validation: SplitStats,
    pub windowing: WindowingMetadata,
    pub epoch_shuffle_algorithm: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WindowingMetadata {
    pub sequence_length: usize,
    pub stride: usize,
    pub padding: String,
    pub document_local: bool,
    pub target_coverage: String,
}

#[derive(Clone, Debug)]
struct SourceDocument {
    index: usize,
    text: String,
    normalized_sha256: [u8; 32],
}

#[derive(Clone, Debug)]
struct SplitPlan {
    train: Vec<usize>,
    validation: Vec<usize>,
    duplicate_groups: usize,
    duplicate_extra_documents: usize,
}

#[derive(Clone, Debug)]
pub struct TokenizedDataset {
    split: DatasetSplit,
    tokens: Vec<u32>,
    document_ranges: Vec<Range<usize>>,
    source_record_indices: Vec<u64>,
}

#[derive(Clone, Copy, Debug)]
struct WindowRef {
    start: usize,
    token_count: usize,
}

pub struct EpochBatchIterator<'a> {
    dataset: &'a TokenizedDataset,
    windows: Vec<WindowRef>,
    order: Vec<usize>,
    cursor: usize,
    batch_size: usize,
    sequence_length: usize,
    device: Device,
}

pub fn prepare_dataset(options: PrepareOptions) -> DataResult<DatasetManifest> {
    if options.sequence_length < 2 {
        return Err(invalid_data("sequence length must be at least 2"));
    }
    if options.vocabulary_size < 260 {
        return Err(invalid_data(
            "byte-level BPE vocabulary must contain at least 256 byte tokens and 4 special tokens",
        ));
    }
    if options.vocabulary_size > i32::MAX as usize {
        return Err(invalid_data(
            "Burn integer tensors require vocabulary IDs to fit in i32",
        ));
    }

    let (documents, source_sha256, source_size_bytes, control_replacements) =
        read_source_documents(&options.source_path)?;
    if let Some(expected) = options.expected_document_count {
        if documents.len() != expected {
            return Err(invalid_data(format!(
                "expected {expected} LF-delimited documents, found {}",
                documents.len()
            )));
        }
    }
    if options.validation_documents == 0 || options.validation_documents >= documents.len() {
        return Err(invalid_data(
            "validation document count must be between 1 and total_documents - 1",
        ));
    }

    let split = build_split_plan(&documents, options.validation_documents, options.split_seed)?;
    validate_reserved_text(&documents)?;

    fs::create_dir_all(&options.output_dir)?;
    let tokenizer_path = options.output_dir.join("tokenizer.json");
    let tokenizer = train_bpe(&documents, &split.train, options.vocabulary_size)?;

    verify_special_tokens(&tokenizer, options.vocabulary_size)?;
    tokenizer.save(&tokenizer_path, false)?;
    let loaded_tokenizer = Tokenizer::from_file(&tokenizer_path)?;
    verify_special_tokens(&loaded_tokenizer, options.vocabulary_size)?;

    let train_path = options.output_dir.join(DatasetSplit::Train.file_name());
    let validation_path = options
        .output_dir
        .join(DatasetSplit::Validation.file_name());
    let train_stats = write_token_file(
        &train_path,
        DatasetSplit::Train,
        &documents,
        &split.train,
        &loaded_tokenizer,
        options.vocabulary_size,
        options.sequence_length,
    )?;
    let validation_stats = write_token_file(
        &validation_path,
        DatasetSplit::Validation,
        &documents,
        &split.validation,
        &loaded_tokenizer,
        options.vocabulary_size,
        options.sequence_length,
    )?;

    let tokenizer_size_bytes = fs::metadata(&tokenizer_path)?.len();
    let manifest = DatasetManifest {
        format_version: TOKEN_FILE_VERSION,
        source_file: options
            .source_path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
        source_size_bytes,
        source_sha256,
        document_boundary_assumption:
            "Each physical LF-delimited record in the source file is one complete document."
                .to_owned(),
        document_count: documents.len(),
        preprocessing_rules: vec![
            "Decode source as strict UTF-8; reject malformed UTF-8 instead of replacing bytes."
                .to_owned(),
            "Treat each physical LF-delimited record as one document; strip only LF and an optional preceding CR."
                .to_owned(),
            "Collapse Unicode whitespace runs to one ASCII space and trim outer whitespace."
                .to_owned(),
            "Replace U+009D with one space; report the zero-based document index and one-based physical line."
                .to_owned(),
            "Preserve case, punctuation, and wiki markup; do not language-filter or lowercase."
                .to_owned(),
            "Detect duplicate documents by SHA-256 of normalized UTF-8 text and keep each duplicate group in one split."
                .to_owned(),
            "Add BOS and EOS IDs to every encoded document; do not concatenate documents."
                .to_owned(),
        ],
        control_replacements,
        duplicate_groups: split.duplicate_groups,
        duplicate_extra_documents: split.duplicate_extra_documents,
        split_algorithm: SPLIT_ALGORITHM.to_owned(),
        split_seed: options.split_seed,
        train_document_count: split.train.len(),
        validation_document_count: split.validation.len(),
        train_record_indices_sha256: hash_indices(&split.train),
        validation_record_indices_sha256: hash_indices(&split.validation),
        tokenizer_crate: "tokenizers".to_owned(),
        tokenizer_version: TOKENIZER_VERSION.to_owned(),
        tokenizer_model: "BPE".to_owned(),
        pre_tokenizer: "ByteLevel(add_prefix_space=false, trim_offsets=true, use_regex=true); no normalizer"
            .to_owned(),
        vocabulary_size: options.vocabulary_size,
        special_tokens: SpecialTokenIds {
            pad: PAD_ID,
            unk: UNK_ID,
            bos: BOS_ID,
            eos: EOS_ID,
        },
        special_token_strings: [
            PAD_TOKEN.to_owned(),
            UNK_TOKEN.to_owned(),
            BOS_TOKEN.to_owned(),
            EOS_TOKEN.to_owned(),
        ],
        tokenizer_file: "tokenizer.json".to_owned(),
        tokenizer_size_bytes,
        tokenizer_sha256: sha256_file(&tokenizer_path)?,
        train: train_stats,
        validation: validation_stats,
        windowing: WindowingMetadata {
            sequence_length: options.sequence_length,
            stride: options.sequence_length - 1,
            padding: "right suffix padding with PAD_ID; padding is not stored in token files"
                .to_owned(),
            document_local: true,
            target_coverage: "Each adjacent pair within a document is a next-token target exactly once; no target crosses a document boundary."
                .to_owned(),
        },
        epoch_shuffle_algorithm: SHUFFLE_ALGORITHM.to_owned(),
    };
    write_checksummed_manifest(&options.output_dir, &manifest)?;
    Ok(manifest)
}

pub fn load_manifest(directory: impl AsRef<Path>) -> DataResult<DatasetManifest> {
    let directory = directory.as_ref();
    let manifest_path = directory.join("manifest.json");
    let checksum_path = directory.join("manifest.sha256");
    let manifest_bytes = fs::read(&manifest_path)?;
    let expected_checksum = fs::read_to_string(checksum_path)?;
    let expected_checksum = expected_checksum.trim();
    let actual_checksum = sha256_bytes(&manifest_bytes);
    if actual_checksum != expected_checksum {
        return Err(invalid_data(format!(
            "manifest checksum mismatch: expected {expected_checksum}, got {actual_checksum}"
        )));
    }
    let manifest: DatasetManifest = serde_json::from_slice(&manifest_bytes)?;
    if manifest.format_version != TOKEN_FILE_VERSION {
        return Err(invalid_data(format!(
            "unsupported manifest format version {}",
            manifest.format_version
        )));
    }
    Ok(manifest)
}

pub fn load_tokenizer(
    directory: impl AsRef<Path>,
    manifest: &DatasetManifest,
) -> DataResult<Tokenizer> {
    let tokenizer_path = directory.as_ref().join(&manifest.tokenizer_file);
    let actual_hash = sha256_file(&tokenizer_path)?;
    if actual_hash != manifest.tokenizer_sha256 {
        return Err(invalid_data(format!(
            "tokenizer checksum mismatch: expected {}, got {actual_hash}",
            manifest.tokenizer_sha256
        )));
    }
    let tokenizer = Tokenizer::from_file(tokenizer_path)?;
    verify_special_tokens(&tokenizer, manifest.vocabulary_size)?;
    Ok(tokenizer)
}

pub fn load_dataset(
    directory: impl AsRef<Path>,
    split: DatasetSplit,
) -> DataResult<(DatasetManifest, TokenizedDataset)> {
    let directory = directory.as_ref();
    let manifest = load_manifest(directory)?;
    let _tokenizer = load_tokenizer(directory, &manifest)?;
    let stats = match split {
        DatasetSplit::Train => &manifest.train,
        DatasetSplit::Validation => &manifest.validation,
    };
    let token_path = directory.join(&stats.artifact_file);
    let actual_hash = sha256_file(&token_path)?;
    if actual_hash != stats.artifact_sha256 {
        return Err(invalid_data(format!(
            "{} checksum mismatch: expected {}, got {actual_hash}",
            stats.artifact_file, stats.artifact_sha256
        )));
    }
    let dataset = TokenizedDataset::read(
        token_path,
        split,
        manifest.vocabulary_size,
        stats.document_count,
    )?;
    Ok((manifest, dataset))
}

impl TokenizedDataset {
    fn read(
        path: impl AsRef<Path>,
        expected_split: DatasetSplit,
        expected_vocabulary_size: usize,
        expected_document_count: usize,
    ) -> DataResult<Self> {
        let mut reader = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != TOKEN_FILE_MAGIC {
            return Err(invalid_data("invalid token artifact magic"));
        }
        let version = read_u32(&mut reader)?;
        let split_id = read_u32(&mut reader)?;
        let vocabulary_size = read_u32(&mut reader)? as usize;
        let document_count = read_u64(&mut reader)? as usize;
        let payload_size = read_u64(&mut reader)?;
        let mut expected_payload_hash = [0u8; 32];
        reader.read_exact(&mut expected_payload_hash)?;
        if version != TOKEN_FILE_VERSION
            || split_id != expected_split.header_id()
            || vocabulary_size != expected_vocabulary_size
            || document_count != expected_document_count
        {
            return Err(invalid_data(
                "token artifact header does not match manifest",
            ));
        }
        if vocabulary_size > i32::MAX as usize {
            return Err(invalid_data(
                "Burn integer tensors require vocabulary IDs to fit in i32",
            ));
        }

        let mut hasher = Sha256::new();
        let mut tokens = Vec::new();
        let mut document_ranges = Vec::with_capacity(document_count);
        let mut source_record_indices = Vec::with_capacity(document_count);
        let mut payload_read = 0u64;
        let mut previous_index = None;
        for _ in 0..document_count {
            let mut index_bytes = [0u8; 8];
            reader.read_exact(&mut index_bytes)?;
            hasher.update(index_bytes);
            payload_read += 8;
            let source_index = u64::from_le_bytes(index_bytes);
            if previous_index.is_some_and(|previous| previous >= source_index) {
                return Err(invalid_data(
                    "token artifact document IDs must be unique and source-ordered",
                ));
            }
            previous_index = Some(source_index);

            let mut length_bytes = [0u8; 4];
            reader.read_exact(&mut length_bytes)?;
            hasher.update(length_bytes);
            payload_read += 4;
            let token_count = u32::from_le_bytes(length_bytes) as usize;
            if token_count < 2 {
                return Err(invalid_data(
                    "each encoded document must contain at least BOS and EOS",
                ));
            }

            let start = tokens.len();
            for _ in 0..token_count {
                let mut token_bytes = [0u8; 4];
                reader.read_exact(&mut token_bytes)?;
                hasher.update(token_bytes);
                payload_read += 4;
                let token_id = u32::from_le_bytes(token_bytes);
                if token_id as usize >= vocabulary_size {
                    return Err(invalid_data(format!(
                        "token ID {token_id} is outside vocabulary size {vocabulary_size}"
                    )));
                }
                tokens.push(token_id);
            }
            let end = tokens.len();
            if tokens[start] != BOS_ID || tokens[end - 1] != EOS_ID {
                return Err(invalid_data(
                    "encoded document must start with BOS and end with EOS",
                ));
            }
            document_ranges.push(start..end);
            source_record_indices.push(source_index);
        }

        if payload_read != payload_size {
            return Err(invalid_data(format!(
                "token artifact payload size mismatch: header says {payload_size}, read {payload_read}"
            )));
        }
        if hasher.finalize().as_slice() != expected_payload_hash {
            return Err(invalid_data("token artifact payload checksum mismatch"));
        }
        let mut trailing = [0u8; 1];
        if reader.read(&mut trailing)? != 0 {
            return Err(invalid_data("token artifact contains trailing bytes"));
        }

        Ok(Self {
            split: expected_split,
            tokens,
            document_ranges,
            source_record_indices,
        })
    }

    pub fn split(&self) -> DatasetSplit {
        self.split
    }

    pub fn document_count(&self) -> usize {
        self.document_ranges.len()
    }

    pub fn document_tokens(&self, document_position: usize) -> Option<&[u32]> {
        self.document_ranges
            .get(document_position)
            .map(|range| &self.tokens[range.clone()])
    }

    pub fn source_record_indices(&self) -> &[u64] {
        &self.source_record_indices
    }

    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn batch_count(&self, sequence_length: usize, batch_size: usize) -> DataResult<usize> {
        if batch_size == 0 {
            return Err(invalid_data("batch size must be positive"));
        }
        let windows = self.make_windows(sequence_length)?;
        Ok(windows.len().div_ceil(batch_size))
    }

    pub fn batches_for_epoch(
        &self,
        sequence_length: usize,
        batch_size: usize,
        shuffle_seed: u64,
        epoch: u64,
        device: &Device,
    ) -> DataResult<EpochBatchIterator<'_>> {
        if batch_size == 0 {
            return Err(invalid_data("batch size must be positive"));
        }
        let windows = self.make_windows(sequence_length)?;
        let mut order: Vec<usize> = (0..windows.len()).collect();
        if self.split == DatasetSplit::Train {
            let epoch_seed = shuffle_seed ^ epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            SplitMix64::new(epoch_seed).shuffle(&mut order);
        }
        Ok(EpochBatchIterator {
            dataset: self,
            windows,
            order,
            cursor: 0,
            batch_size,
            sequence_length,
            device: device.clone(),
        })
    }

    /// Returns a deterministic shuffled subset of batches, useful for quick validation.
    /// `max_batches == 0` is rejected; use `batches_for_epoch` for a full split.
    pub fn sampled_batches(
        &self,
        sequence_length: usize,
        batch_size: usize,
        sample_seed: u64,
        max_batches: usize,
        device: &Device,
    ) -> DataResult<EpochBatchIterator<'_>> {
        if batch_size == 0 || max_batches == 0 {
            return Err(invalid_data(
                "sampled validation needs positive batch and batch-count values",
            ));
        }
        let windows = self.make_windows(sequence_length)?;
        let mut order: Vec<usize> = (0..windows.len()).collect();
        SplitMix64::new(sample_seed).shuffle(&mut order);
        order.truncate(max_batches.saturating_mul(batch_size).min(order.len()));
        Ok(EpochBatchIterator {
            dataset: self,
            windows,
            order,
            cursor: 0,
            batch_size,
            sequence_length,
            device: device.clone(),
        })
    }

    /// Returns an exact digest and target count for the deterministic validation window subset.
    /// A zero `max_batches` selects the full split.
    pub fn sampled_window_fingerprint(
        &self,
        sequence_length: usize,
        batch_size: usize,
        sample_seed: u64,
        max_batches: usize,
    ) -> DataResult<(usize, u64, String)> {
        if batch_size == 0 {
            return Err(invalid_data("batch size must be positive"));
        }
        let windows = self.make_windows(sequence_length)?;
        let mut order: Vec<usize> = (0..windows.len()).collect();
        if max_batches > 0 {
            SplitMix64::new(sample_seed).shuffle(&mut order);
            order.truncate(max_batches.saturating_mul(batch_size).min(order.len()));
        }
        let mut hasher = Sha256::new();
        hasher.update(b"OctoX validation windows v1\0");
        let mut targets = 0u64;
        for &index in &order {
            let window = windows[index];
            hasher.update((window.token_count as u64).to_le_bytes());
            let tokens = &self.tokens[window.start..window.start + window.token_count];
            for token in tokens {
                hasher.update(token.to_le_bytes());
            }
            targets += tokens
                .iter()
                .skip(1)
                .filter(|&&token| token != PAD_ID)
                .count() as u64;
        }
        Ok((order.len(), targets, format!("{:x}", hasher.finalize())))
    }

    fn make_windows(&self, sequence_length: usize) -> DataResult<Vec<WindowRef>> {
        let mut windows = Vec::new();
        for range in &self.document_ranges {
            for (start, token_count) in window_spans(range.len(), sequence_length)? {
                windows.push(WindowRef {
                    start: range.start + start,
                    token_count,
                });
            }
        }
        Ok(windows)
    }
}

impl EpochBatchIterator<'_> {
    /// Returns the next token batch and its number of non-padding next-token targets.
    /// The count is computed from window metadata so training need not reduce a GPU tensor.
    pub fn next_with_target_count(&mut self) -> Option<(Tensor<2, Int>, u64)> {
        self.next_with_target_counts()
            .map(|(tokens, target_count, _)| (tokens, target_count))
    }

    /// Returns the next token batch, its total target count, and the per-row target counts.
    /// Row counts let gradient accumulation weight micro-batches exactly like a full batch.
    pub fn next_with_target_counts(&mut self) -> Option<(Tensor<2, Int>, u64, Vec<u64>)> {
        if self.cursor >= self.order.len() {
            return None;
        }
        let end = (self.cursor + self.batch_size).min(self.order.len());
        let rows = end - self.cursor;
        let mut ids = vec![PAD_ID as i32; rows * self.sequence_length];
        let mut target_count = 0u64;
        let mut row_target_counts = Vec::with_capacity(rows);
        for (row, &order_index) in self.order[self.cursor..end].iter().enumerate() {
            let window = self.windows[order_index];
            let source = &self.dataset.tokens[window.start..window.start + window.token_count];
            let row_targets = window.token_count.saturating_sub(1) as u64;
            target_count += row_targets;
            row_target_counts.push(row_targets);
            let destination_start = row * self.sequence_length;
            for (column, token_id) in source.iter().enumerate() {
                ids[destination_start + column] = *token_id as i32;
            }
        }
        self.cursor = end;
        Some((
            Tensor::<2, Int>::from_data(
                TensorData::new(ids, [rows, self.sequence_length]),
                &self.device,
            ),
            target_count,
            row_target_counts,
        ))
    }

    pub fn skip_batches(&mut self, count: usize) -> DataResult<()> {
        let batch_count = self.order.len().div_ceil(self.batch_size);
        if count > batch_count {
            return Err(invalid_data(format!(
                "cannot skip {count} batches from an epoch with {batch_count} batches"
            )));
        }
        self.cursor = count.saturating_mul(self.batch_size).min(self.order.len());
        Ok(())
    }
}

impl Iterator for EpochBatchIterator<'_> {
    type Item = Tensor<2, Int>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_with_target_count().map(|(tokens, _)| tokens)
    }
}

fn read_source_documents(
    path: &Path,
) -> DataResult<(Vec<SourceDocument>, String, u64, Vec<ControlReplacement>)> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut source_hasher = Sha256::new();
    let mut raw = Vec::new();
    let mut documents = Vec::new();
    let mut replacements = Vec::new();
    let mut source_size_bytes = 0u64;

    loop {
        raw.clear();
        let bytes_read = reader.read_until(b'\n', &mut raw)?;
        if bytes_read == 0 {
            break;
        }
        source_size_bytes += bytes_read as u64;
        source_hasher.update(&raw);
        if raw.last() == Some(&b'\n') {
            raw.pop();
            if raw.last() == Some(&b'\r') {
                raw.pop();
            }
        }
        let document_index = documents.len();
        let text = std::str::from_utf8(&raw).map_err(|error| {
            invalid_data(format!(
                "record {} is not valid UTF-8: {error}",
                document_index + 1
            ))
        })?;
        let (normalized, replacement_count) = normalize_document(text);
        if normalized.is_empty() {
            return Err(invalid_data(format!(
                "record {} is empty after whitespace normalization",
                document_index + 1
            )));
        }
        if replacement_count > 0 {
            replacements.push(ControlReplacement {
                document_index,
                physical_line: document_index + 1,
                from: "U+009D".to_owned(),
                to: "U+0020 SPACE".to_owned(),
                count: replacement_count,
            });
        }
        let normalized_sha256: [u8; 32] = Sha256::digest(normalized.as_bytes()).into();
        documents.push(SourceDocument {
            index: document_index,
            text: normalized,
            normalized_sha256,
        });
    }

    Ok((
        documents,
        hex(&source_hasher.finalize()),
        source_size_bytes,
        replacements,
    ))
}

fn normalize_document(text: &str) -> (String, usize) {
    let mut normalized = String::with_capacity(text.len());
    let mut pending_space = false;
    let mut replacement_count = 0usize;
    let mut chars = text.chars().peekable();
    while let Some(mut ch) = chars.next() {
        // The Python corpus builder escapes in-document newlines/tabs so each
        // physical line remains exactly one source document.
        if ch == '\\' {
            match chars.peek().copied() {
                Some('n') => {
                    chars.next();
                    while normalized.ends_with(' ') {
                        normalized.pop();
                    }
                    normalized.push('\n');
                    pending_space = false;
                    continue;
                }
                Some('t') => {
                    chars.next();
                    while normalized.ends_with(' ') {
                        normalized.pop();
                    }
                    normalized.push('\t');
                    pending_space = false;
                    continue;
                }
                _ => {}
            }
        }
        if ch == '\u{009D}' {
            ch = ' ';
            replacement_count += 1;
        }
        if ch.is_whitespace() {
            pending_space = !normalized.is_empty() && !normalized.ends_with('\n');
            continue;
        }
        if pending_space {
            normalized.push(' ');
            pending_space = false;
        }
        normalized.push(ch);
    }
    (normalized, replacement_count)
}

fn build_split_plan(
    documents: &[SourceDocument],
    validation_count: usize,
    seed: u64,
) -> DataResult<SplitPlan> {
    if validation_count == 0 || validation_count >= documents.len() {
        return Err(invalid_data("invalid validation split size"));
    }

    let mut group_positions: HashMap<[u8; 32], usize> = HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for document in documents {
        if let Some(&group_position) = group_positions.get(&document.normalized_sha256) {
            groups[group_position].push(document.index);
        } else {
            let group_position = groups.len();
            group_positions.insert(document.normalized_sha256, group_position);
            groups.push(vec![document.index]);
        }
    }
    let duplicate_groups = groups.iter().filter(|group| group.len() > 1).count();
    let duplicate_extra_documents = groups
        .iter()
        .map(|group| group.len().saturating_sub(1))
        .sum();

    SplitMix64::new(seed).shuffle(&mut groups);
    let mut predecessor: Vec<Option<(usize, usize)>> = vec![None; validation_count + 1];
    predecessor[0] = Some((0, usize::MAX));
    for (group_index, group) in groups.iter().enumerate() {
        let group_size = group.len();
        if group_size > validation_count {
            continue;
        }
        for count in (group_size..=validation_count).rev() {
            if predecessor[count].is_none() && predecessor[count - group_size].is_some() {
                predecessor[count] = Some((count - group_size, group_index));
            }
        }
    }
    if predecessor[validation_count].is_none() {
        return Err(invalid_data(format!(
            "cannot make an exact {validation_count}-document validation split without separating duplicate groups"
        )));
    }

    let mut validation_groups = HashSet::new();
    let mut count = validation_count;
    while count > 0 {
        let (previous_count, group_index) =
            predecessor[count].ok_or_else(|| invalid_data("broken validation split backtrace"))?;
        if group_index == usize::MAX {
            return Err(invalid_data("broken validation split group index"));
        }
        validation_groups.insert(group_index);
        count = previous_count;
    }

    let mut train = Vec::with_capacity(documents.len() - validation_count);
    let mut validation = Vec::with_capacity(validation_count);
    for (group_index, group) in groups.iter().enumerate() {
        let destination = if validation_groups.contains(&group_index) {
            &mut validation
        } else {
            &mut train
        };
        destination.extend(group.iter().copied());
    }
    train.sort_unstable();
    validation.sort_unstable();
    if validation.len() != validation_count || train.len() + validation.len() != documents.len() {
        return Err(invalid_data("split produced unexpected document counts"));
    }
    Ok(SplitPlan {
        train,
        validation,
        duplicate_groups,
        duplicate_extra_documents,
    })
}

fn validate_reserved_text(documents: &[SourceDocument]) -> DataResult<()> {
    let reserved = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN];
    for document in documents {
        if let Some(token) = reserved
            .iter()
            .find(|token| document.text.contains(**token))
        {
            return Err(invalid_data(format!(
                "document {} contains reserved tokenizer marker {token}",
                document.index
            )));
        }
    }
    Ok(())
}

fn train_bpe(
    documents: &[SourceDocument],
    training_indices: &[usize],
    vocabulary_size: usize,
) -> DataResult<Tokenizer> {
    tokenizers::parallelism::set_parallelism(false);
    let byte_level = ByteLevel::new(false, true, true);
    let initial_alphabet: HashSet<char> = ByteLevel::alphabet().into_iter().collect();
    let mut trainer = BpeTrainer::builder()
        .vocab_size(vocabulary_size)
        .min_frequency(1)
        .show_progress(false)
        .special_tokens(vec![
            AddedToken::from(PAD_TOKEN.to_owned(), true),
            AddedToken::from(UNK_TOKEN.to_owned(), true),
            AddedToken::from(BOS_TOKEN.to_owned(), true),
            AddedToken::from(EOS_TOKEN.to_owned(), true),
        ])
        .initial_alphabet(initial_alphabet)
        .build();
    trainer.feed(
        training_indices
            .iter()
            .map(|index| documents[*index].text.as_str()),
        |text| {
            let mut pretokenized = PreTokenizedString::from(text);
            byte_level.pre_tokenize(&mut pretokenized)?;
            Ok(pretokenized
                .get_splits(OffsetReferential::Normalized, OffsetType::Byte)
                .into_iter()
                .map(|(piece, _, _)| piece.to_owned())
                .collect())
        },
    )?;
    let model = BPE::builder().unk_token(UNK_TOKEN.to_owned()).build()?;
    let mut model = model;
    let special_tokens = trainer.train(&mut model)?;
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(byte_level));
    tokenizer.add_special_tokens(&special_tokens);
    verify_special_tokens(&tokenizer, vocabulary_size)?;
    Ok(tokenizer)
}

fn verify_special_tokens(tokenizer: &Tokenizer, vocabulary_size: usize) -> DataResult<()> {
    let actual_vocab_size = tokenizer.get_vocab_size(true);
    if actual_vocab_size != vocabulary_size {
        return Err(invalid_data(format!(
            "expected vocabulary size {vocabulary_size}, got {actual_vocab_size}"
        )));
    }
    for (token, expected_id) in [
        (PAD_TOKEN, PAD_ID),
        (UNK_TOKEN, UNK_ID),
        (BOS_TOKEN, BOS_ID),
        (EOS_TOKEN, EOS_ID),
    ] {
        let actual_id = tokenizer.token_to_id(token);
        if actual_id != Some(expected_id) {
            return Err(invalid_data(format!(
                "special token {token} must have ID {expected_id}, got {actual_id:?}"
            )));
        }
    }
    Ok(())
}

fn write_token_file(
    path: &Path,
    split: DatasetSplit,
    documents: &[SourceDocument],
    indices: &[usize],
    tokenizer: &Tokenizer,
    vocabulary_size: usize,
    sequence_length: usize,
) -> DataResult<SplitStats> {
    let temporary_path = path.with_extension("u32.tmp");
    let file = File::create(&temporary_path)?;
    let mut writer = BufWriter::new(file);
    writer.write_all(&[0u8; TOKEN_FILE_HEADER_BYTES as usize])?;

    let mut payload_hasher = Sha256::new();
    let mut payload_size = 0u64;
    let mut content_token_count = 0u64;
    let mut total_token_count = 0u64;
    let mut unknown_token_count = 0u64;
    let mut window_count = 0u64;
    let mut padded_token_slots = 0u64;
    let mut expected_targets = 0u64;

    for &index in indices {
        let document = &documents[index];
        let encoding = tokenizer.encode(document.text.as_str(), false)?;
        let content_ids = encoding.get_ids();
        if content_ids.iter().any(|id| *id as usize >= vocabulary_size) {
            return Err(invalid_data(format!(
                "tokenizer emitted out-of-range ID for document {}",
                document.index
            )));
        }
        if content_ids
            .iter()
            .any(|id| matches!(*id, PAD_ID | BOS_ID | EOS_ID))
        {
            return Err(invalid_data(format!(
                "document {} encoded as a reserved PAD/BOS/EOS token",
                document.index
            )));
        }
        let document_token_count = content_ids.len() + 2;
        let document_token_count_u32 = u32::try_from(document_token_count)
            .map_err(|_| invalid_data("document token count exceeds u32 format limit"))?;

        let mut prefix = [0u8; 12];
        prefix[..8].copy_from_slice(&(document.index as u64).to_le_bytes());
        prefix[8..].copy_from_slice(&document_token_count_u32.to_le_bytes());
        writer.write_all(&prefix)?;
        payload_hasher.update(prefix);
        payload_size += prefix.len() as u64;

        write_token(&mut writer, &mut payload_hasher, &mut payload_size, BOS_ID)?;
        for token_id in content_ids {
            write_token(
                &mut writer,
                &mut payload_hasher,
                &mut payload_size,
                *token_id,
            )?;
        }
        write_token(&mut writer, &mut payload_hasher, &mut payload_size, EOS_ID)?;

        content_token_count += content_ids.len() as u64;
        total_token_count += document_token_count as u64;
        unknown_token_count += content_ids.iter().filter(|id| **id == UNK_ID).count() as u64;
        let (document_windows, document_padding, document_targets) =
            calculate_window_stats(document_token_count, sequence_length)?;
        window_count += document_windows;
        padded_token_slots += document_padding;
        expected_targets += document_targets;
    }

    let target_count = total_token_count - indices.len() as u64;
    if expected_targets != target_count {
        return Err(invalid_data(format!(
            "windowing generated {expected_targets} targets, expected {target_count}"
        )));
    }
    let payload_hash: [u8; 32] = payload_hasher.finalize().into();
    writer.seek(SeekFrom::Start(0))?;
    writer.write_all(TOKEN_FILE_MAGIC)?;
    writer.write_all(&TOKEN_FILE_VERSION.to_le_bytes())?;
    writer.write_all(&split.header_id().to_le_bytes())?;
    writer.write_all(&(vocabulary_size as u32).to_le_bytes())?;
    writer.write_all(&(indices.len() as u64).to_le_bytes())?;
    writer.write_all(&payload_size.to_le_bytes())?;
    writer.write_all(&payload_hash)?;
    writer.flush()?;
    drop(writer);
    fs::rename(&temporary_path, path)?;

    let average_content_tokens_per_document =
        content_token_count as f64 / indices.len().max(1) as f64;
    let unknown_token_rate = unknown_token_count as f64 / content_token_count.max(1) as f64;
    let file_size = fs::metadata(path)?.len();
    Ok(SplitStats {
        document_count: indices.len(),
        content_token_count,
        total_token_count,
        unknown_token_count,
        unknown_token_rate,
        average_content_tokens_per_document,
        window_count,
        padded_token_slots,
        dropped_next_token_targets: 0,
        artifact_file: split.file_name().to_owned(),
        artifact_size_bytes: file_size,
        artifact_sha256: sha256_file(path)?,
    })
}

fn write_token(
    writer: &mut BufWriter<File>,
    hasher: &mut Sha256,
    payload_size: &mut u64,
    token_id: u32,
) -> DataResult<()> {
    let bytes = token_id.to_le_bytes();
    writer.write_all(&bytes)?;
    hasher.update(bytes);
    *payload_size += bytes.len() as u64;
    Ok(())
}

fn calculate_window_stats(
    document_token_count: usize,
    sequence_length: usize,
) -> DataResult<(u64, u64, u64)> {
    let spans = window_spans(document_token_count, sequence_length)?;
    let windows = spans.len() as u64;
    let padding = spans
        .iter()
        .map(|(_, actual_tokens)| sequence_length.saturating_sub(*actual_tokens) as u64)
        .sum();
    let targets: u64 = spans
        .iter()
        .map(|(_, actual_tokens)| actual_tokens.saturating_sub(1) as u64)
        .sum();
    if targets != (document_token_count - 1) as u64 {
        return Err(invalid_data(
            "windowing omitted or duplicated next-token targets",
        ));
    }
    Ok((windows, padding, targets))
}

fn window_spans(document_length: usize, sequence_length: usize) -> DataResult<Vec<(usize, usize)>> {
    if sequence_length < 2 || document_length < 2 {
        return Err(invalid_data(
            "windowing requires documents and sequences of at least two tokens",
        ));
    }
    let stride = sequence_length - 1;
    let mut spans = Vec::new();
    let mut start = 0usize;
    while start + 1 < document_length {
        let token_count = (document_length - start).min(sequence_length);
        spans.push((start, token_count));
        if start + token_count == document_length {
            break;
        }
        start += stride;
    }
    Ok(spans)
}

fn write_checksummed_manifest(output_dir: &Path, manifest: &DatasetManifest) -> DataResult<()> {
    let manifest_path = output_dir.join("manifest.json");
    let temporary_path = output_dir.join(".manifest.json.tmp");
    let checksum_path = output_dir.join("manifest.sha256");
    let checksum_temporary_path = output_dir.join(".manifest.sha256.tmp");

    let mut manifest_bytes = serde_json::to_vec_pretty(manifest)?;
    manifest_bytes.push(b'\n');
    fs::write(&temporary_path, &manifest_bytes)?;
    fs::rename(&temporary_path, &manifest_path)?;

    let checksum = format!("{}\n", sha256_bytes(&manifest_bytes));
    fs::write(&checksum_temporary_path, checksum)?;
    fs::rename(&checksum_temporary_path, checksum_path)?;
    Ok(())
}

fn hash_indices(indices: &[usize]) -> String {
    let mut hasher = Sha256::new();
    for index in indices {
        hasher.update((*index as u64).to_le_bytes());
    }
    hex(&hasher.finalize())
}

fn sha256_file(path: &Path) -> DataResult<String> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let bytes_read = reader.read(&mut buffer)?;
        if bytes_read == 0 {
            break;
        }
        hasher.update(&buffer[..bytes_read]);
    }
    Ok(hex(&hasher.finalize()))
}

fn sha256_bytes(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn hex(bytes: &[u8]) -> String {
    let mut result = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        write!(&mut result, "{byte:02x}").expect("writing to a String cannot fail");
    }
    result
}

fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn invalid_data(message: impl Into<String>) -> Box<dyn Error + Send + Sync> {
    Box::new(io::Error::new(io::ErrorKind::InvalidData, message.into()))
}

#[derive(Clone, Copy, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        assert!(bound > 0);
        let bound = bound as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let value = self.next_u64();
            if value >= threshold {
                return (value % bound) as usize;
            }
        }
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for index in (1..values.len()).rev() {
            let other = self.below(index + 1);
            values.swap(index, other);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_shuffle_is_stable() {
        let mut first: Vec<_> = (0..20).collect();
        let mut second = first.clone();
        SplitMix64::new(SPLIT_SEED).shuffle(&mut first);
        SplitMix64::new(SPLIT_SEED).shuffle(&mut second);
        assert_eq!(first, second);
        assert_ne!(first, (0..20).collect::<Vec<_>>());
    }

    #[test]
    fn window_stats_cover_all_targets_for_short_exact_and_partial_windows() {
        for (document_tokens, sequence_length, expected_windows, expected_padding) in
            [(2, 8, 1, 6), (4, 4, 1, 0), (6, 4, 2, 1), (9, 4, 3, 1)]
        {
            let (windows, padding, targets) =
                calculate_window_stats(document_tokens, sequence_length).unwrap();
            assert_eq!(windows, expected_windows);
            assert_eq!(padding, expected_padding);
            assert_eq!(targets, (document_tokens - 1) as u64);

            let mut target_counts = vec![0usize; document_tokens - 1];
            for (start, actual_tokens) in window_spans(document_tokens, sequence_length).unwrap() {
                for target_index in start + 1..start + actual_tokens {
                    target_counts[target_index - 1] += 1;
                }
            }
            assert_eq!(target_counts, vec![1; document_tokens - 1]);
        }
    }

    #[test]
    fn split_groups_duplicate_documents_and_hits_exact_count() {
        let texts = [
            "one",
            "two",
            "duplicate",
            "four",
            "duplicate",
            "six",
            "seven",
            "eight",
        ];
        let documents: Vec<_> = texts
            .iter()
            .enumerate()
            .map(|(index, text)| SourceDocument {
                index,
                text: (*text).to_owned(),
                normalized_sha256: Sha256::digest(text.as_bytes()).into(),
            })
            .collect();
        let plan = build_split_plan(&documents, 2, SPLIT_SEED).unwrap();
        assert_eq!(plan.train.len(), 6);
        assert_eq!(plan.validation.len(), 2);
        assert_eq!(plan.duplicate_groups, 1);
        let duplicate_train = plan.train.contains(&2);
        assert_eq!(duplicate_train, plan.train.contains(&4));
        assert_eq!(plan.validation.contains(&2), plan.validation.contains(&4));
        assert_ne!(plan.train.contains(&2), plan.validation.contains(&2));
    }
}
