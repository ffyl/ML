//! Streaming JSONL SFT dataset with low-RAM indexing, exact prompt/response
//! token boundaries, prompt masking, truncation, and deterministic shuffling.

use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use tokenizers::Tokenizer;

use super::masked_loss::IGNORE_INDEX;

#[derive(Clone, Debug, Deserialize)]
pub struct SftRecord {
    #[serde(default)]
    pub instruction: String,
    #[serde(default)]
    pub input: Option<String>,
    #[serde(default)]
    pub context: Option<String>,
    pub output: String,
}

impl SftRecord {
    pub fn validate(&self, line: usize) -> Result<(), String> {
        let has_prompt = !self.instruction.trim().is_empty()
            || self
                .input
                .as_deref()
                .is_some_and(|value| !value.trim().is_empty())
            || self
                .context
                .as_deref()
                .is_some_and(|value| !value.trim().is_empty());
        if !has_prompt {
            return Err(format!(
                "JSONL line {line}: record needs nonempty instruction, input, or context"
            ));
        }
        if self.output.trim().is_empty() {
            return Err(format!("JSONL line {line}: record output must be nonempty"));
        }
        Ok(())
    }

    /// Canonical Alpaca-style prompt. Prompt and response are tokenized
    /// separately so the response boundary is exact regardless of BPE merges.
    pub fn prompt_text(&self) -> String {
        let mut prompt = String::new();
        if let Some(context) = self
            .context
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            prompt.push_str("### Context:\n");
            prompt.push_str(context);
            prompt.push_str("\n\n");
        }
        let instruction = self.instruction.trim();
        if !instruction.is_empty() {
            prompt.push_str("### Instruction:\n");
            prompt.push_str(instruction);
            prompt.push_str("\n\n");
        }
        if let Some(input) = self
            .input
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            prompt.push_str("### Input:\n");
            prompt.push_str(input);
            prompt.push_str("\n\n");
        }
        prompt.push_str("### Response:\n");
        prompt
    }
}

/// An encoded SFT example with prompt/response masks already applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedExample {
    pub input_ids: Vec<i32>,
    pub labels: Vec<i32>,
    pub prompt_tokens: usize,
    pub response_tokens: usize,
    pub truncated_prompt: usize,
    pub truncated_response: usize,
}

impl EncodedExample {
    pub fn valid_targets(&self) -> usize {
        self.labels
            .iter()
            .filter(|label| **label != IGNORE_INDEX as i32)
            .count()
    }
}

/// Builds a single training example from already-tokenized prompt and response
/// pieces. The sequence is `[BOS] + prompt + response + [EOS]`. BOS, prompt, and
/// padding are masked to `-100`; response tokens and EOS remain supervised.
///
/// Truncation drops prompt tokens from the left first, then trims the response
/// tail, always preserving the response boundary and EOS.
pub fn build_example(
    prompt_tokens: &[u32],
    response_tokens: &[u32],
    max_len: usize,
    bos_id: u32,
    eos_id: u32,
) -> Result<EncodedExample, String> {
    if max_len < 3 {
        return Err("max sequence length must be at least 3 (BOS + response + EOS)".to_owned());
    }
    let mut prompt = prompt_tokens.to_vec();
    let mut response = response_tokens.to_vec();
    let mut truncated_prompt = 0usize;
    let mut truncated_response = 0usize;

    let mut overflow = (1 + prompt.len() + response.len() + 1).saturating_sub(max_len);
    if overflow > 0 {
        let drop_prompt = overflow.min(prompt.len());
        prompt.drain(0..drop_prompt);
        truncated_prompt += drop_prompt;
        overflow -= drop_prompt;
    }
    if overflow > 0 {
        // Keep at least one response token if possible so the example remains
        // a valid next-token supervision target. EOS is added after truncation.
        let keep_min = 1usize.min(response.len());
        let removable = response.len().saturating_sub(keep_min);
        let drop_response = overflow.min(removable);
        let new_len = response.len() - drop_response;
        response.truncate(new_len);
        truncated_response += drop_response;
        overflow -= drop_response;
    }
    if overflow > 0 {
        return Err(format!(
            "sequence cannot fit max_len={max_len} while preserving BOS/response/EOS boundary"
        ));
    }

    let mut input_ids = Vec::with_capacity(1 + prompt.len() + response.len() + 1);
    let mut labels = Vec::with_capacity(input_ids.capacity());
    input_ids.push(bos_id as i32);
    labels.push(IGNORE_INDEX as i32);
    for token in &prompt {
        input_ids.push(*token as i32);
        labels.push(IGNORE_INDEX as i32);
    }
    for token in &response {
        input_ids.push(*token as i32);
        labels.push(*token as i32);
    }
    input_ids.push(eos_id as i32);
    labels.push(eos_id as i32);

    debug_assert_eq!(input_ids.len(), labels.len());
    debug_assert!(input_ids.len() <= max_len);
    Ok(EncodedExample {
        input_ids,
        labels,
        prompt_tokens: prompt.len(),
        response_tokens: response.len(),
        truncated_prompt,
        truncated_response,
    })
}

pub fn encode_record(
    record: &SftRecord,
    tokenizer: &Tokenizer,
    max_len: usize,
    vocab_size: usize,
    bos_id: u32,
    eos_id: u32,
) -> Result<EncodedExample, String> {
    let prompt = tokenizer
        .encode(record.prompt_text(), false)
        .map_err(|error| format!("prompt tokenization failed: {error}"))?;
    let response = tokenizer
        .encode(record.output.as_str(), false)
        .map_err(|error| format!("response tokenization failed: {error}"))?;
    if prompt.get_ids().iter().any(|id| *id as usize >= vocab_size)
        || response
            .get_ids()
            .iter()
            .any(|id| *id as usize >= vocab_size)
    {
        return Err("tokenizer emitted tokens outside the model vocabulary".to_owned());
    }
    build_example(
        prompt.get_ids(),
        response.get_ids(),
        max_len,
        bos_id,
        eos_id,
    )
}

/// A padded batch ready to upload to the compute device.
#[derive(Clone, Debug)]
pub struct SftBatch {
    pub input_ids: Vec<i32>,
    pub labels: Vec<i32>,
    pub batch_size: usize,
    pub seq_len: usize,
    pub valid_targets: usize,
    pub examples: usize,
}

/// Right-pads examples to the longest sequence in the batch. Input padding uses
/// `pad_id`; label padding uses `-100` so it never contributes to the loss.
pub fn collate_batch(examples: &[EncodedExample], pad_id: u32) -> Result<SftBatch, String> {
    if examples.is_empty() {
        return Err("cannot collate an empty SFT batch".to_owned());
    }
    let seq_len = examples
        .iter()
        .map(|example| example.input_ids.len())
        .max()
        .unwrap_or(0);
    if seq_len < 2 {
        return Err("SFT batch sequence length must be at least 2".to_owned());
    }
    let mut input_ids = Vec::with_capacity(examples.len() * seq_len);
    let mut labels = Vec::with_capacity(examples.len() * seq_len);
    let mut valid_targets = 0usize;
    for example in examples {
        if example.input_ids.len() != example.labels.len() {
            return Err("example input_ids/labels length mismatch".to_owned());
        }
        input_ids.extend_from_slice(&example.input_ids);
        input_ids.extend(std::iter::repeat_n(
            pad_id as i32,
            seq_len - example.input_ids.len(),
        ));
        labels.extend_from_slice(&example.labels);
        labels.extend(std::iter::repeat_n(
            IGNORE_INDEX as i32,
            seq_len - example.labels.len(),
        ));
        valid_targets += example.valid_targets();
    }
    Ok(SftBatch {
        input_ids,
        labels,
        batch_size: examples.len(),
        seq_len,
        valid_targets,
        examples: examples.len(),
    })
}

/// Streaming JSONL index. Only one byte offset per record is held in memory;
/// records are parsed on demand so large datasets do not need to fit in RAM.
#[derive(Clone, Debug)]
pub struct SftDataset {
    path: PathBuf,
    offsets: Vec<u64>,
}

impl SftDataset {
    pub fn index(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)
            .map_err(|error| format!("could not open SFT JSONL {}: {error}", path.display()))?;
        let mut reader = BufReader::new(file);
        let mut offsets = Vec::new();
        let mut offset = 0u64;
        let mut line = String::new();
        let mut line_number = 0usize;
        loop {
            line.clear();
            let bytes = reader
                .read_line(&mut line)
                .map_err(|error| format!("could not read SFT JSONL: {error}"))?;
            if bytes == 0 {
                break;
            }
            line_number += 1;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                offset += bytes as u64;
                continue;
            }
            let record: SftRecord = serde_json::from_str(trimmed).map_err(|error| {
                format!(
                    "invalid JSONL at line {line_number} of {}: {error}",
                    path.display()
                )
            })?;
            record.validate(line_number)?;
            offsets.push(offset);
            offset += bytes as u64;
        }
        if offsets.is_empty() {
            return Err(format!(
                "SFT dataset {} contains no records",
                path.display()
            ));
        }
        Ok(Self { path, offsets })
    }

    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn open_reader(&self) -> Result<SftRecordReader, String> {
        let mut file =
            File::open(&self.path).map_err(|error| format!("could not open SFT JSONL: {error}"))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|error| format!("could not seek SFT JSONL: {error}"))?;
        Ok(SftRecordReader {
            file,
            offsets: self.offsets.clone(),
        })
    }

    /// Deterministic SplitMix64 Fisher-Yates order for an epoch. Only the
    /// index vector is shuffled, not the records themselves.
    pub fn shuffled_order(&self, seed: u64, epoch: u64) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.offsets.len()).collect();
        let mut state = seed
            .wrapping_add(epoch.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(0xD1B5_4A32_D192_ED03);
        for index in (1..order.len()).rev() {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let bound = (index as u64) + 1;
            let swap_index = (z % bound) as usize;
            order.swap(index, swap_index);
        }
        order
    }
}

pub struct SftRecordReader {
    file: File,
    offsets: Vec<u64>,
}

impl SftRecordReader {
    pub fn read(&mut self, index: usize) -> Result<SftRecord, String> {
        let offset = *self
            .offsets
            .get(index)
            .ok_or_else(|| format!("SFT record index {index} out of range"))?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|error| format!("could not seek SFT JSONL: {error}"))?;
        let mut line = String::new();
        let mut reader = BufReader::new(&mut self.file);
        let bytes = reader
            .read_line(&mut line)
            .map_err(|error| format!("could not read SFT record: {error}"))?;
        if bytes == 0 {
            return Err(format!("SFT record index {index} points past EOF"));
        }
        let record: SftRecord = serde_json::from_str(line.trim())
            .map_err(|error| format!("invalid SFT record at index {index}: {error}"))?;
        record.validate(index + 1)?;
        Ok(record)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;

    fn temp_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "octox_sft_test_{}_{}_{}",
            name,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn indexes_and_reads_jsonl_records_without_loading_them() {
        let dir = temp_path("jsonl");
        let path = dir.join("data.jsonl");
        let mut file = File::create(&path).unwrap();
        writeln!(
            file,
            "{}",
            serde_json::json!({"instruction":"Say hi","input":"world","output":"hi world"})
        )
        .unwrap();
        writeln!(file).unwrap();
        writeln!(
            file,
            "{}",
            serde_json::json!({"context":"ctx","instruction":"Do it","output":"done"})
        )
        .unwrap();
        let dataset = SftDataset::index(&path).unwrap();
        assert_eq!(dataset.len(), 2);
        let mut reader = dataset.open_reader().unwrap();
        assert_eq!(reader.read(0).unwrap().output, "hi world");
        let second = reader.read(1).unwrap();
        assert_eq!(second.context.as_deref(), Some("ctx"));
        assert_eq!(
            second.prompt_text(),
            "### Context:\nctx\n\n### Instruction:\nDo it\n\n### Response:\n"
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_malformed_or_empty_records() {
        let dir = temp_path("bad");
        let path = dir.join("bad.jsonl");
        fs::write(&path, "{\"instruction\":\"x\",\"output\":\"\"}\n").unwrap();
        assert!(SftDataset::index(&path).is_err());
        fs::write(&path, "not json\n").unwrap();
        assert!(SftDataset::index(&path).is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn masks_prompt_and_padding_but_supervises_response_and_eos() {
        let example = build_example(&[10, 11, 12], &[20, 21], 16, 2, 3).unwrap();
        assert_eq!(example.input_ids, vec![2, 10, 11, 12, 20, 21, 3]);
        assert_eq!(example.labels, vec![-100, -100, -100, -100, 20, 21, 3]);
        assert_eq!(example.prompt_tokens, 3);
        assert_eq!(example.response_tokens, 2);
        assert_eq!(example.valid_targets(), 3);

        let padded = build_example(&[10], &[20], 16, 2, 3).unwrap();
        let batch = collate_batch(&[example, padded], 0).unwrap();
        assert_eq!(batch.shape(), [2, 7]);
        // Second row: [BOS, prompt, response, EOS, PAD, PAD, PAD]
        assert_eq!(&batch.input_ids[7..], &[2, 10, 20, 3, 0, 0, 0]);
        assert_eq!(&batch.labels[7..], &[-100, -100, 20, 3, -100, -100, -100]);
        assert_eq!(batch.valid_targets, 5);
    }

    #[test]
    fn loss_mask_starts_strictly_after_response_boundary_and_includes_eos() {
        let prompt = [10, 11, 12, 13];
        let response = [20, 21, 22];
        let example = build_example(&prompt, &response, 20, 2, 3).unwrap();
        assert_eq!(example.input_ids, vec![2, 10, 11, 12, 13, 20, 21, 22, 3]);
        assert_eq!(
            example.labels,
            vec![-100, -100, -100, -100, -100, 20, 21, 22, 3]
        );
        assert_eq!(example.prompt_tokens, prompt.len());
        assert_eq!(example.response_tokens, response.len());
        // BOS + prompt are masked; response and trailing EOS are supervised.
        let first_response = 1 + example.prompt_tokens;
        assert!(example.labels[..first_response].iter().all(|label| *label == -100));
        assert_eq!(example.input_ids[first_response], response[0] as i32);
        assert_eq!(example.labels[first_response], response[0] as i32);
        assert_eq!(*example.labels.last().unwrap(), 3);
        assert_eq!(*example.input_ids.last().unwrap(), 3);
        assert_eq!(example.valid_targets(), response.len() + 1);

        let padded = build_example(&[11], &[20], 20, 2, 3).unwrap();
        let batch = collate_batch(&[example, padded], 0).unwrap();
        assert_eq!(batch.seq_len, 9);
        let second_row = &batch.labels[9..];
        assert_eq!(second_row[..4], [-100, -100, 20, 3]);
        assert!(second_row[4..].iter().all(|label| *label == -100));
        assert_eq!(batch.valid_targets, 4 + 2);
    }

    #[test]
    fn truncates_prompt_from_left_then_response_tail_keeping_eos() {
        let example = build_example(&[1, 2, 3, 4], &[10, 11, 12, 13, 14], 5, 2, 3).unwrap();
        // max_len=5: drop 4 prompt tokens first -> [BOS, resp0..resp2, EOS]? Let's
        // compute: total 1+4+5+1=11, overflow 6; drop 4 prompt (len 7), then drop
        // 2 response tail => response [10,11,12], total 5.
        assert_eq!(example.input_ids, vec![2, 10, 11, 12, 3]);
        assert_eq!(example.labels, vec![-100, 10, 11, 12, 3]);
        assert_eq!(example.truncated_prompt, 4);
        assert_eq!(example.truncated_response, 2);
        assert_eq!(example.response_tokens, 3);
        assert_eq!(example.input_ids.last(), Some(&3));
        assert_eq!(example.valid_targets(), 4);

        let prompt_fit = build_example(&[1, 2, 3, 4], &[10, 11], 6, 2, 3).unwrap();
        // total 1+4+2+1=8, overflow 2 -> drop 2 prompt from left.
        assert_eq!(prompt_fit.input_ids, vec![2, 3, 4, 10, 11, 3]);
        assert_eq!(prompt_fit.labels, vec![-100, -100, -100, 10, 11, 3]);
        assert_eq!(prompt_fit.truncated_prompt, 2);
        assert_eq!(prompt_fit.truncated_response, 0);
        assert!(build_example(&[1], &[10], 2, 2, 3).is_err());
    }

    #[test]
    fn epoch_shuffle_is_deterministic_and_complete() {
        let dir = temp_path("shuffle");
        let path = dir.join("data.jsonl");
        let mut file = File::create(&path).unwrap();
        for index in 0..32 {
            writeln!(
                file,
                "{}",
                serde_json::json!({"instruction": format!("q{index}"), "output": "a"})
            )
            .unwrap();
        }
        let dataset = SftDataset::index(&path).unwrap();
        let a = dataset.shuffled_order(42, 0);
        let b = dataset.shuffled_order(42, 0);
        let c = dataset.shuffled_order(42, 1);
        assert_eq!(a, b);
        assert_ne!(a, c);
        let mut sorted = a.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..32).collect::<Vec<_>>());
        fs::remove_dir_all(dir).unwrap();
    }
}

impl SftBatch {
    pub fn shape(&self) -> [usize; 2] {
        [self.batch_size, self.seq_len]
    }
}
