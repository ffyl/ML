//! Real-tokenizer audit and context-aware preparation for SFT JSONL datasets.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use super::dataset::{SftDataset, SftRecord, build_example, encode_record};
use crate::data::wiki::{BOS_ID, EOS_ID, VOCAB_SIZE};
use crate::models::stop_conditions::rust_brace_depth;

fn default_contexts() -> Vec<usize> {
    vec![256, 512]
}

#[derive(Clone, Debug, Serialize)]
pub struct LengthStats {
    pub count: usize,
    pub min: usize,
    pub mean: f64,
    pub median: usize,
    pub p90: usize,
    pub p95: usize,
    pub p99: usize,
    pub max: usize,
}

fn summarize(mut values: Vec<usize>) -> LengthStats {
    if values.is_empty() {
        return LengthStats {
            count: 0,
            min: 0,
            mean: 0.0,
            median: 0,
            p90: 0,
            p95: 0,
            p99: 0,
            max: 0,
        };
    }
    values.sort_unstable();
    let quantile = |fraction: f64| -> usize {
        let index = ((values.len() - 1) as f64 * fraction).round() as usize;
        values[index.min(values.len() - 1)]
    };
    let sum: usize = values.iter().sum();
    LengthStats {
        count: values.len(),
        min: values[0],
        mean: sum as f64 / values.len() as f64,
        median: quantile(0.5),
        p90: quantile(0.9),
        p95: quantile(0.95),
        p99: quantile(0.99),
        max: values[values.len() - 1],
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct QualityStats {
    pub boundary_ok: usize,
    pub context_records: usize,
    pub code_like_records: usize,
    pub brace_balanced_outputs: usize,
    pub brace_unclosed_outputs: usize,
    pub brace_negative_outputs: usize,
    pub output_cap_700_hits: usize,
    pub degenerate_outputs: usize,
}

impl QualityStats {
    fn observe(&mut self, record: &SftRecord) {
        if record.prompt_text().ends_with("### Response:\n") {
            self.boundary_ok += 1;
        }
        if record
            .context
            .as_deref()
            .is_some_and(|value| !value.trim().is_empty())
        {
            self.context_records += 1;
        }
        if let Some(depth) = code_structure_depth(record) {
            self.code_like_records += 1;
            if depth == 0 {
                self.brace_balanced_outputs += 1;
            } else if depth > 0 {
                self.brace_unclosed_outputs += 1;
            } else {
                self.brace_negative_outputs += 1;
            }
        }
        if record.output.chars().count() >= 700 {
            self.output_cap_700_hits += 1;
        }
        if repeated_output(&record.output) {
            self.degenerate_outputs += 1;
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ContextAudit {
    pub context_length: usize,
    pub fits_without_truncation: usize,
    pub overflow: usize,
    pub overflow_percent: f64,
    pub records_truncated: usize,
    pub prompt_truncated_tokens: usize,
    pub response_truncated_tokens: usize,
    pub max_truncated_tokens_in_record: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct TokenStats {
    pub prompt: LengthStats,
    pub response: LengthStats,
    pub total_with_bos_eos: LengthStats,
}

#[derive(Clone, Debug, Serialize)]
pub struct MaskExample {
    pub line: usize,
    pub category: String,
    pub prompt_tokens: usize,
    pub response_tokens: usize,
    pub total_tokens: usize,
    pub input_ids: Vec<i32>,
    pub labels: Vec<i32>,
    pub active_positions: Vec<usize>,
    pub active_token_ids: Vec<i32>,
    pub decoded_prompt: String,
    pub decoded_response: String,
    pub decoded_active: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct FileAudit {
    pub path: String,
    pub bytes: u64,
    pub records: usize,
    pub invalid_records: usize,
    pub json_parse_errors: usize,
    pub unique_records: usize,
    pub duplicate_records: usize,
    pub token_stats: TokenStats,
    pub total_char_stats: LengthStats,
    pub categories: BTreeMap<String, usize>,
    pub quality: QualityStats,
    pub contexts: Vec<ContextAudit>,
    pub mask_examples: Vec<MaskExample>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AuditReport {
    pub format_version: u32,
    pub tokenizer: String,
    pub tokenizer_vocab_size: usize,
    pub bos_id: u32,
    pub eos_id: u32,
    pub contexts_requested: Vec<usize>,
    pub files: Vec<FileAudit>,
    pub train_validation_exact_overlap: Option<usize>,
}

struct Candidate {
    line: usize,
    record: SftRecord,
    prompt_ids: Vec<u32>,
    response_ids: Vec<u32>,
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0xD1B5_4A32_D192_ED03),
        }
    }

    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }
}

fn repeated_output(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    for period in 2..=16usize {
        let span = period * 3;
        if words.len() < span {
            break;
        }
        for start in 0..=words.len() - span {
            let block = &words[start..start + period];
            if (1..3).all(|repeat| {
                &words[start + repeat * period..start + (repeat + 1) * period] == block
            }) && block.join(" ").len() >= 4
            {
                return true;
            }
        }
    }
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    lines.windows(3).any(|window| {
        window[0].len() >= 8 && window[0] == window[1] && window[1] == window[2]
    })
}

pub fn infer_category(record: &SftRecord) -> &'static str {
    let instruction = record.instruction.trim();
    if record
        .context
        .as_deref()
        .is_some_and(|value| value.trim_start().starts_with("You are a Linux shell assistant"))
    {
        "linux_dialogue"
    } else if instruction.starts_with("Continue the following") {
        "continuation"
    } else if instruction.starts_with("Write ") && instruction.contains("source code for the file")
    {
        "language_file"
    } else if record
        .input
        .as_deref()
        .is_some_and(|value| !value.trim().is_empty())
        || instruction.contains("Rust")
    {
        "rust_task"
    } else {
        "qa_pair"
    }
}

/// Returns the brace depth of the actual code structure, or `None` when the
/// output is prose (rust task explanations, QA, text continuation).
fn code_structure_depth(record: &SftRecord) -> Option<i32> {
    let instruction = record.instruction.trim();
    let category = infer_category(record);
    if instruction == "Continue the following code naturally." {
        let input = record.input.as_deref().unwrap_or("");
        Some(rust_brace_depth(&format!("{input}\n{}", record.output), 0))
    } else if category == "language_file" {
        Some(rust_brace_depth(&record.output, 0))
    } else {
        None
    }
}

fn quality_rejection(record: &SftRecord) -> Option<&'static str> {
    // Keep structurally partial code slices: continuation records are often
    // valid fragments of a larger source file. Only drop clear defects.
    if repeated_output(&record.output) {
        return Some("degenerate");
    }
    if record.output.chars().count() >= 700 {
        return Some("output_cap");
    }
    None
}

fn canonical_key(record: &SftRecord) -> String {
    format!(
        "{}\u{1f}{}\u{1f}{}\u{1f}{}",
        record.instruction,
        record.input.as_deref().unwrap_or(""),
        record.context.as_deref().unwrap_or(""),
        record.output
    )
}

fn tokenize_record(
    record: &SftRecord,
    tokenizer: &Tokenizer,
) -> Result<(Vec<u32>, Vec<u32>), String> {
    let prompt = tokenizer
        .encode(record.prompt_text(), false)
        .map_err(|error| format!("prompt tokenization failed: {error}"))?;
    let response = tokenizer
        .encode(record.output.as_str(), false)
        .map_err(|error| format!("response tokenization failed: {error}"))?;
    let prompt_ids = prompt.get_ids().to_vec();
    let response_ids = response.get_ids().to_vec();
    if prompt_ids
        .iter()
        .chain(response_ids.iter())
        .any(|id| *id as usize >= VOCAB_SIZE)
    {
        return Err("tokenizer emitted tokens outside the model vocabulary".to_owned());
    }
    Ok((prompt_ids, response_ids))
}

struct ContextAccumulator {
    context_length: usize,
    fits_without_truncation: usize,
    overflow: usize,
    records_truncated: usize,
    prompt_truncated_tokens: usize,
    response_truncated_tokens: usize,
    max_truncated_tokens_in_record: usize,
}

impl ContextAccumulator {
    fn new(context_length: usize) -> Self {
        Self {
            context_length,
            fits_without_truncation: 0,
            overflow: 0,
            records_truncated: 0,
            prompt_truncated_tokens: 0,
            response_truncated_tokens: 0,
            max_truncated_tokens_in_record: 0,
        }
    }

    fn observe(&mut self, prompt_ids: &[u32], response_ids: &[u32]) -> Result<(), String> {
        let total = 1 + prompt_ids.len() + response_ids.len() + 1;
        if total <= self.context_length {
            self.fits_without_truncation += 1;
            return Ok(());
        }
        self.overflow += 1;
        let example = build_example(
            prompt_ids,
            response_ids,
            self.context_length,
            BOS_ID,
            EOS_ID,
        )?;
        let removed = example.truncated_prompt + example.truncated_response;
        self.prompt_truncated_tokens += example.truncated_prompt;
        self.response_truncated_tokens += example.truncated_response;
        if removed > 0 {
            self.records_truncated += 1;
        }
        self.max_truncated_tokens_in_record = self.max_truncated_tokens_in_record.max(removed);
        Ok(())
    }

    fn finish(self, records: usize) -> ContextAudit {
        ContextAudit {
            context_length: self.context_length,
            fits_without_truncation: self.fits_without_truncation,
            overflow: self.overflow,
            overflow_percent: if records == 0 {
                0.0
            } else {
                self.overflow as f64 / records as f64 * 100.0
            },
            records_truncated: self.records_truncated,
            prompt_truncated_tokens: self.prompt_truncated_tokens,
            response_truncated_tokens: self.response_truncated_tokens,
            max_truncated_tokens_in_record: self.max_truncated_tokens_in_record,
        }
    }
}

fn record_mask_example(
    candidate: &Candidate,
    tokenizer: &Tokenizer,
    max_context: usize,
) -> Result<MaskExample, String> {
    let prompt_ids = &candidate.prompt_ids;
    let response_ids = &candidate.response_ids;
    let example = build_example(
        prompt_ids,
        response_ids,
        max_context,
        BOS_ID,
        EOS_ID,
    )?;
    let active_positions: Vec<usize> = example
        .labels
        .iter()
        .enumerate()
        .filter(|(_, label)| **label != super::masked_loss::IGNORE_INDEX as i32)
        .map(|(position, _)| position)
        .collect();
    let active_token_ids: Vec<i32> = active_positions
        .iter()
        .map(|position| example.input_ids[*position])
        .collect();
    let active_u32: Vec<u32> = active_token_ids.iter().map(|id| *id as u32).collect();
    let decoded_prompt = tokenizer
        .decode(prompt_ids, false)
        .map_err(|error| format!("prompt decode failed: {error}"))?;
    let decoded_response = tokenizer
        .decode(response_ids, false)
        .map_err(|error| format!("response decode failed: {error}"))?;
    let decoded_active = tokenizer
        .decode(&active_u32, false)
        .map_err(|error| format!("active token decode failed: {error}"))?;
    Ok(MaskExample {
        line: candidate.line,
        category: infer_category(&candidate.record).to_owned(),
        prompt_tokens: prompt_ids.len(),
        response_tokens: response_ids.len(),
        total_tokens: 1 + prompt_ids.len() + response_ids.len() + 1,
        input_ids: example.input_ids,
        labels: example.labels,
        active_positions,
        active_token_ids,
        decoded_prompt,
        decoded_response,
        decoded_active,
    })
}

/// Audits one JSONL split with the real tokenizer used for SFT.
pub fn audit_file(
    path: &Path,
    tokenizer: &Tokenizer,
    contexts: &[usize],
    sample_limit: usize,
    sample_seed: u64,
) -> Result<(FileAudit, HashSet<String>), String> {
    let file = File::open(path)
        .map_err(|error| format!("could not open SFT JSONL {}: {error}", path.display()))?;
    let bytes = fs::metadata(path)
        .map_err(|error| format!("could not stat {}: {error}", path.display()))?
        .len();
    let contexts_to_measure = if contexts.is_empty() {
        default_contexts()
    } else {
        contexts.to_vec()
    };
    let max_context = contexts_to_measure.iter().copied().max().unwrap_or(512);
    let mut accumulators: Vec<ContextAccumulator> = contexts_to_measure
        .iter()
        .map(|context| ContextAccumulator::new(*context))
        .collect();
    let mut prompt_lengths = Vec::new();
    let mut response_lengths = Vec::new();
    let mut total_lengths = Vec::new();
    let mut char_lengths = Vec::new();
    let mut categories: BTreeMap<String, usize> = BTreeMap::new();
    let mut quality = QualityStats::default();
    let mut unique = HashSet::new();
    let mut duplicate_records = 0usize;
    let mut records = 0usize;
    let mut invalid_records = 0usize;
    let mut json_parse_errors = 0usize;
    let mut rng = SplitMix64::new(sample_seed);
    let mut reservoir: Vec<Candidate> = Vec::new();
    let mut eligible_seen = 0usize;

    for (line_index, line) in BufReader::new(file).lines().enumerate() {
        let line_number = line_index + 1;
        let line = line.map_err(|error| format!("could not read {}: {error}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let record: SftRecord = match serde_json::from_str(trimmed) {
            Ok(record) => record,
            Err(_) => {
                json_parse_errors += 1;
                invalid_records += 1;
                continue;
            }
        };
        if record.validate(line_number).is_err() {
            invalid_records += 1;
            continue;
        }
        records += 1;
        let key = canonical_key(&record);
        if !unique.insert(key) {
            duplicate_records += 1;
        }
        let (prompt_ids, response_ids) = tokenize_record(&record, tokenizer)
            .map_err(|error| format!("line {line_number}: {error}"))?;
        let total = 1 + prompt_ids.len() + response_ids.len() + 1;
        let category = infer_category(&record);
        *categories.entry(category.to_owned()).or_default() += 1;
        quality.observe(&record);
        for accumulator in &mut accumulators {
            accumulator
                .observe(&prompt_ids, &response_ids)
                .map_err(|error| format!("line {line_number}: {error}"))?;
        }
        prompt_lengths.push(prompt_ids.len());
        response_lengths.push(response_ids.len());
        total_lengths.push(total);
        char_lengths.push(
            record.instruction.chars().count()
                + record.input.as_deref().map_or(0, |value| value.chars().count())
                + record
                    .context
                    .as_deref()
                    .map_or(0, |value| value.chars().count())
                + record.output.chars().count(),
        );

        if sample_limit > 0 && total <= max_context {
            eligible_seen += 1;
            let candidate = Candidate {
                line: line_number,
                record: record.clone(),
                prompt_ids: prompt_ids.clone(),
                response_ids: response_ids.clone(),
            };
            if reservoir.len() < sample_limit {
                reservoir.push(candidate);
            } else {
                let slot = (rng.next() % eligible_seen as u64) as usize;
                if slot < sample_limit {
                    reservoir[slot] = candidate;
                }
            }
        }
    }

    let mut mask_examples = Vec::with_capacity(reservoir.len());
    for candidate in &reservoir {
        mask_examples.push(record_mask_example(candidate, tokenizer, max_context)?);
    }
    let report = FileAudit {
        path: path.display().to_string(),
        bytes,
        records,
        invalid_records,
        json_parse_errors,
        unique_records: unique.len(),
        duplicate_records,
        token_stats: TokenStats {
            prompt: summarize(prompt_lengths),
            response: summarize(response_lengths),
            total_with_bos_eos: summarize(total_lengths),
        },
        total_char_stats: summarize(char_lengths),
        categories,
        quality,
        contexts: accumulators
            .into_iter()
            .map(|accumulator| accumulator.finish(records))
            .collect(),
        mask_examples,
    };
    Ok((report, unique))
}

pub fn audit_paths(
    tokenizer_path: &Path,
    train_path: &Path,
    validation_path: Option<&Path>,
    contexts: &[usize],
    sample_limit: usize,
) -> Result<AuditReport, String> {
    let tokenizer = Tokenizer::from_file(tokenizer_path)
        .map_err(|error| format!("could not load tokenizer {}: {error}", tokenizer_path.display()))?;
    let (train, train_keys) = audit_file(
        train_path,
        &tokenizer,
        contexts,
        sample_limit,
        SAMPLE_SEED,
    )?;
    let mut files = vec![train];
    let mut overlap = None;
    if let Some(validation_path) = validation_path {
        let (validation, validation_keys) = audit_file(
            validation_path,
            &tokenizer,
            contexts,
            sample_limit,
            SAMPLE_SEED.wrapping_add(1),
        )?;
        overlap = Some(validation_keys.intersection(&train_keys).count());
        files.push(validation);
    }
    let contexts_requested = if contexts.is_empty() {
        default_contexts()
    } else {
        contexts.to_vec()
    };
    Ok(AuditReport {
        format_version: 1,
        tokenizer: tokenizer_path.display().to_string(),
        tokenizer_vocab_size: tokenizer.get_vocab_size(false),
        bos_id: BOS_ID,
        eos_id: EOS_ID,
        contexts_requested,
        files,
        train_validation_exact_overlap: overlap,
    })
}

pub const SAMPLE_SEED: u64 = 20_261_223;

#[derive(Clone, Debug, Serialize)]
pub struct FileSummary {
    pub path: String,
    pub records: usize,
    pub size_bytes: u64,
    pub sha256: String,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct PrepareSkipped {
    pub train_invalid: usize,
    pub validation_invalid: usize,
    pub train_duplicate_within: usize,
    pub validation_duplicate_within: usize,
    pub train_duplicate_of_validation: usize,
    pub train_too_long: usize,
    pub validation_too_long: usize,
    pub train_degenerate: usize,
    pub validation_degenerate: usize,
    pub train_output_cap: usize,
    pub validation_output_cap: usize,
    pub train_fits: usize,
    pub validation_fits: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct SplitSummary {
    pub records: usize,
    pub token_stats: TokenStats,
    pub total_char_stats: LengthStats,
    pub categories: BTreeMap<String, usize>,
    pub quality: QualityStats,
}

#[derive(Clone, Debug, Serialize)]
pub struct PrepareReport {
    pub format_version: u32,
    pub dry_run: bool,
    pub source_train: String,
    pub source_validation: String,
    pub source_train_sha256: String,
    pub source_validation_sha256: String,
    pub tokenizer: String,
    pub tokenizer_sha256: String,
    pub context_length: usize,
    pub split_seed: u64,
    pub test_percent: usize,
    pub budget_rule: String,
    pub split_rule: String,
    pub skipped: PrepareSkipped,
    pub splits: BTreeMap<String, SplitSummary>,
    pub files: BTreeMap<String, FileSummary>,
    pub pipeline_verified: bool,
    pub pipeline_verified_records: usize,
    pub output_dir: Option<String>,
}

#[derive(Clone, Debug)]
struct KeptLine {
    raw_line: String,
    token_length: usize,
    prompt_length: usize,
    response_length: usize,
    chars: usize,
    category: &'static str,
    quality: QualityStats,
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path)
        .map_err(|error| format!("could not open {} for hashing: {error}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let read = std::io::Read::read(&mut file, &mut buffer)
            .map_err(|error| format!("could not read {} for hashing: {error}", path.display()))?;
        if read == 0 {
            break;
        }
        hash.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn test_bucket(key: &str, seed: u64) -> u64 {
    let mut hash = Sha256::new();
    hash.update(seed.to_le_bytes());
    hash.update(key.as_bytes());
    let digest = hash.finalize();
    u64::from_be_bytes(digest[..8].try_into().expect("sha256 prefix"))
}

fn summarize_kept(lines: &[KeptLine]) -> Result<SplitSummary, String> {
    let mut token_lengths = Vec::with_capacity(lines.len());
    let mut prompt_lengths = Vec::with_capacity(lines.len());
    let mut response_lengths = Vec::with_capacity(lines.len());
    let mut char_lengths = Vec::with_capacity(lines.len());
    let mut categories: BTreeMap<String, usize> = BTreeMap::new();
    let mut quality = QualityStats::default();
    for line in lines {
        token_lengths.push(line.token_length);
        prompt_lengths.push(line.prompt_length);
        response_lengths.push(line.response_length);
        char_lengths.push(line.chars);
        *categories.entry(line.category.to_owned()).or_default() += 1;
        quality.boundary_ok += line.quality.boundary_ok;
        quality.context_records += line.quality.context_records;
        quality.code_like_records += line.quality.code_like_records;
        quality.brace_balanced_outputs += line.quality.brace_balanced_outputs;
        quality.brace_unclosed_outputs += line.quality.brace_unclosed_outputs;
        quality.brace_negative_outputs += line.quality.brace_negative_outputs;
        quality.output_cap_700_hits += line.quality.output_cap_700_hits;
        quality.degenerate_outputs += line.quality.degenerate_outputs;
    }
    Ok(SplitSummary {
        records: lines.len(),
        token_stats: TokenStats {
            prompt: summarize(prompt_lengths),
            response: summarize(response_lengths),
            total_with_bos_eos: summarize(token_lengths),
        },
        total_char_stats: summarize(char_lengths),
        categories,
        quality,
    })
}

fn check_output_split(
    path: &Path,
    expected_records: usize,
    context_length: usize,
    tokenizer: &Tokenizer,
) -> Result<usize, String> {
    let dataset = SftDataset::index(path)?;
    if dataset.len() != expected_records {
        return Err(format!(
            "{} indexed {} records, expected {expected_records}",
            path.display(),
            dataset.len()
        ));
    }
    let mut reader = dataset.open_reader()?;
    for index in 0..dataset.len() {
        let record = reader.read(index)?;
        let example = encode_record(
            &record,
            tokenizer,
            context_length,
            VOCAB_SIZE,
            BOS_ID,
            EOS_ID,
        )
        .map_err(|error| format!("{} record {}: {error}", path.display(), index + 1))?;
        if example.truncated_prompt != 0 || example.truncated_response != 0 {
            return Err(format!(
                "{} record {} unexpectedly truncates",
                path.display(),
                index + 1
            ));
        }
        if example.input_ids.len() > context_length {
            return Err(format!(
                "{} record {} exceeds context length",
                path.display(),
                index + 1
            ));
        }
    }
    Ok(dataset.len())
}

/// Prepares a new token-budgeted SFT dataset without touching source files.
/// Only records whose full `[BOS] + prompt + response + [EOS]` fit the context
/// are kept; validation records stay validation, and source train records are
/// deterministically assigned to train/test by a seeded SHA-256 bucket.
pub fn prepare_dataset(
    tokenizer_path: &Path,
    train_path: &Path,
    validation_path: &Path,
    output_dir: &Path,
    context_length: usize,
    split_seed: u64,
    test_percent: usize,
    dry_run: bool,
) -> Result<PrepareReport, String> {
    if context_length < 3 {
        return Err("context length must be at least 3".to_owned());
    }
    if test_percent > 100 {
        return Err("test percent must be in 0..=100".to_owned());
    }
    if !dry_run && output_dir.exists() {
        return Err(format!(
            "output directory already exists: {} (choose a new name)",
            output_dir.display()
        ));
    }
    let tokenizer = Tokenizer::from_file(tokenizer_path)
        .map_err(|error| format!("could not load tokenizer {}: {error}", tokenizer_path.display()))?;
    let mut skipped = PrepareSkipped::default();
    let mut seen_validation: HashSet<String> = HashSet::new();
    let mut seen_train: HashSet<String> = HashSet::new();
    let mut splits: BTreeMap<String, Vec<KeptLine>> = BTreeMap::new();
    splits.insert("train".to_owned(), Vec::new());
    splits.insert("validation".to_owned(), Vec::new());
    splits.insert("test".to_owned(), Vec::new());

    let mut load_split = |path: &Path, is_validation: bool| -> Result<(), String> {
        let file = File::open(path)
            .map_err(|error| format!("could not open SFT JSONL {}: {error}", path.display()))?;
        for (line_index, line) in BufReader::new(file).lines().enumerate() {
            let line_number = line_index + 1;
            let line = line.map_err(|error| format!("could not read {}: {error}", path.display()))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let record: SftRecord = match serde_json::from_str(trimmed) {
                Ok(record) => record,
                Err(_) => {
                    if is_validation {
                        skipped.validation_invalid += 1;
                    } else {
                        skipped.train_invalid += 1;
                    }
                    continue;
                }
            };
            if record.validate(line_number).is_err() {
                if is_validation {
                    skipped.validation_invalid += 1;
                } else {
                    skipped.train_invalid += 1;
                }
                continue;
            }
            let key = canonical_key(&record);
            if is_validation {
                if !seen_validation.insert(key.clone()) {
                    skipped.validation_duplicate_within += 1;
                    continue;
                }
            } else if seen_validation.contains(&key) {
                skipped.train_duplicate_of_validation += 1;
                continue;
            } else if !seen_train.insert(key.clone()) {
                skipped.train_duplicate_within += 1;
                continue;
            }
            let (prompt_ids, response_ids) = tokenize_record(&record, &tokenizer)
                .map_err(|error| format!("line {line_number}: {error}"))?;
            let token_length = 1 + prompt_ids.len() + response_ids.len() + 1;
            if token_length > context_length {
                if is_validation {
                    skipped.validation_too_long += 1;
                } else {
                    skipped.train_too_long += 1;
                }
                continue;
            }
            if let Some(reason) = quality_rejection(&record) {
                match (is_validation, reason) {
                    (true, "degenerate") => skipped.validation_degenerate += 1,
                    (false, "degenerate") => skipped.train_degenerate += 1,
                    (true, "output_cap") => skipped.validation_output_cap += 1,
                    (false, "output_cap") => skipped.train_output_cap += 1,
                    _ => {}
                }
                continue;
            }
            if is_validation {
                skipped.validation_fits += 1;
            } else {
                skipped.train_fits += 1;
            }
            let category = infer_category(&record);
            let mut quality = QualityStats::default();
            quality.observe(&record);
            let chars = record.instruction.chars().count()
                + record.input.as_deref().map_or(0, |value| value.chars().count())
                + record
                    .context
                    .as_deref()
                    .map_or(0, |value| value.chars().count())
                + record.output.chars().count();
            let split = if is_validation {
                "validation"
            } else if test_percent > 0 && test_bucket(&key, split_seed) % 100 < test_percent as u64 {
                "test"
            } else {
                "train"
            };
            splits.entry(split.to_owned()).or_default().push(KeptLine {
                raw_line: trimmed.to_owned(),
                token_length,
                prompt_length: prompt_ids.len(),
                response_length: response_ids.len(),
                chars,
                category,
                quality,
            });
        }
        Ok(())
    };

    load_split(validation_path, true)?;
    load_split(train_path, false)?;

    let mut summaries: BTreeMap<String, SplitSummary> = BTreeMap::new();
    for (name, lines) in &splits {
        summaries.insert(name.clone(), summarize_kept(lines)?);
    }
    let mut report = PrepareReport {
        format_version: 1,
        dry_run,
        source_train: train_path.display().to_string(),
        source_validation: validation_path.display().to_string(),
        source_train_sha256: sha256_file(train_path)?,
        source_validation_sha256: sha256_file(validation_path)?,
        tokenizer: tokenizer_path.display().to_string(),
        tokenizer_sha256: sha256_file(tokenizer_path)?,
        context_length,
        split_seed,
        test_percent,
        budget_rule: "keep only records with 1 + BOS + prompt_tokens + response_tokens + EOS <= context_length; no truncation; drop repeated/degenerate outputs and 700-char output-cap hits; structurally partial code slices are kept and reported".to_owned(),
        split_rule: "validation stays validation; source train records with SHA-256(seed_le_bytes || canonical_record) % 100 < test_percent go to test, rest to train; exact duplicates removed with validation priority".to_owned(),
        skipped,
        splits: summaries,
        files: BTreeMap::new(),
        pipeline_verified: false,
        pipeline_verified_records: 0,
        output_dir: if dry_run {
            None
        } else {
            Some(output_dir.display().to_string())
        },
    };

    if !dry_run {
        fs::create_dir_all(output_dir).map_err(|error| {
            format!(
                "could not create output directory {}: {error}",
                output_dir.display()
            )
        })?;
        let mut verified = 0usize;
        for (name, lines) in &splits {
            let file_name = format!("sft_{name}.jsonl");
            let path = output_dir.join(&file_name);
            let mut file = File::create(&path)
                .map_err(|error| format!("could not create {}: {error}", path.display()))?;
            for line in lines {
                writeln!(file, "{}", line.raw_line)
                    .map_err(|error| format!("could not write {}: {error}", path.display()))?;
            }
            file.flush()
                .map_err(|error| format!("could not flush {}: {error}", path.display()))?;
            drop(file);
            let size = fs::metadata(&path)
                .map_err(|error| format!("could not stat {}: {error}", path.display()))?
                .len();
            verified += check_output_split(&path, lines.len(), context_length, &tokenizer)?;
            report.files.insert(
                name.clone(),
                FileSummary {
                    path: path.display().to_string(),
                    records: lines.len(),
                    size_bytes: size,
                    sha256: sha256_file(&path)?,
                },
            );
        }
        report.pipeline_verified = true;
        report.pipeline_verified_records = verified;
        let manifest_path = output_dir.join("manifest.json");
        let manifest = serde_json::to_string_pretty(&report)
            .map_err(|error| format!("could not serialize manifest: {error}"))?;
        fs::write(&manifest_path, manifest + "\n")
            .map_err(|error| format!("could not write {}: {error}", manifest_path.display()))?;
    }
    Ok(report)
}

/// Lightweight default metadata for CLI/help and tests.
pub fn default_training_contexts() -> Vec<usize> {
    default_contexts()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_summary_is_stable_and_handles_empty() {
        let empty = summarize(Vec::new());
        assert_eq!(empty.count, 0);
        let stats = summarize(vec![5, 1, 3, 2, 4]);
        assert_eq!(stats.count, 5);
        assert_eq!(stats.min, 1);
        assert_eq!(stats.median, 3);
        assert_eq!(stats.max, 5);
        assert!((stats.mean - 3.0).abs() < 1e-9);
    }

    #[test]
    fn categories_match_manifest_partition_for_representative_records() {
        let rust_task = SftRecord {
            instruction: "Explain what Rust ownership means.".to_owned(),
            input: None,
            context: None,
            output: "Ownership tracks unique resources.".to_owned(),
        };
        assert_eq!(infer_category(&rust_task), "rust_task");
        let linux = SftRecord {
            instruction: "Show files".to_owned(),
            input: None,
            context: Some("You are a Linux shell assistant. Return concise commands.".to_owned()),
            output: "ls".to_owned(),
        };
        assert_eq!(infer_category(&linux), "linux_dialogue");
        let continuation = SftRecord {
            instruction: "Continue the following text naturally.".to_owned(),
            input: Some("Once upon a time".to_owned()),
            context: None,
            output: "there was a model.".to_owned(),
        };
        assert_eq!(infer_category(&continuation), "continuation");
        let language = SftRecord {
            instruction: "Write Python source code for the file `x.py`.".to_owned(),
            input: None,
            context: None,
            output: "print('x')".to_owned(),
        };
        assert_eq!(infer_category(&language), "language_file");
    }

    #[test]
    fn test_split_bucket_is_deterministic_and_seed_sensitive() {
        let key = "instruction\u{1f}\u{1f}\u{1f}output";
        let a = test_bucket(key, 7);
        let b = test_bucket(key, 7);
        let c = test_bucket(key, 8);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn repeated_output_detects_loops_but_not_normal_code() {
        assert!(repeated_output("the same line of text\nthe same line of text\nthe same line of text"));
        assert!(!repeated_output("fn main() {\n    let x = 1;\n}"));
    }
}

/// Path helper kept public for callers/tests that build sibling outputs.
pub fn sibling_output_dir(base_dir: &Path, context_length: usize) -> PathBuf {
    base_dir.join(format!("sft_prepared_{context_length}"))
}
