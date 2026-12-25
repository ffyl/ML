//! Independent LoRA adapter checkpoint format.
//!
//! An adapter checkpoint lives in its own directory and never modifies the base
//! model checkpoint. The directory contains:
//! - `adapter.json`: format metadata, base identity, model/tokenizer/config info,
//!   LoRA targets/rank/alpha, and deterministic weight checksum.
//! - `adapter.bin`: magic/version header plus little-endian FP32 LoRA weights in
//!   the canonical layer/target/A-then-B order.
//! - optional `optimizer.bpk`: separate training optimizer state for resume.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use burn::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::models::transformer::LowRankTransformerConfig;

use super::lora::{LoraAdapter, LoraConfig};

pub const ADAPTER_FORMAT_VERSION: u32 = 1;
const ADAPTER_MAGIC: &[u8; 8] = b"OXLORA01";
const ADAPTER_BIN_VERSION: u32 = 1;

pub type AdapterResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelConfigRecord {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub seq_len: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub pad_token_id: usize,
    pub tie_weights: bool,
    pub moe_enabled: bool,
    pub moe_experts: usize,
    pub moe_start_layer: usize,
}

impl ModelConfigRecord {
    pub fn from_config(config: &LowRankTransformerConfig) -> Self {
        Self {
            vocab_size: config.vocab_size,
            d_model: config.d_model,
            n_heads: config.n_heads,
            seq_len: config.seq_len,
            d_ff: config.d_ff,
            n_layers: config.n_layers,
            pad_token_id: config.pad_token_id,
            tie_weights: config.tie_weights,
            moe_enabled: config.moe_enabled,
            moe_experts: config.moe_experts,
            moe_start_layer: config.moe_start_layer,
        }
    }

    pub fn to_config(&self) -> LowRankTransformerConfig {
        LowRankTransformerConfig {
            vocab_size: self.vocab_size,
            d_model: self.d_model,
            n_heads: self.n_heads,
            seq_len: self.seq_len,
            d_ff: self.d_ff,
            n_layers: self.n_layers,
            pad_token_id: self.pad_token_id,
            tie_weights: self.tie_weights,
            moe_enabled: self.moe_enabled,
            moe_experts: self.moe_experts,
            moe_start_layer: self.moe_start_layer,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AdapterTrainingState {
    pub completed_steps: usize,
    pub next_epoch: u64,
    pub next_position: usize,
    /// Param IDs in optimizer traversal order, needed to restore AdamW state.
    pub parameter_ids: Vec<u64>,
    #[serde(default)]
    pub optimizer_sha256: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdapterMetadata {
    pub format_version: u32,
    /// SHA-256 of the base checkpoint model file at adapter creation time.
    pub base_model_sha256: String,
    #[serde(default)]
    pub base_checkpoint_identity: Option<String>,
    #[serde(default)]
    pub tokenizer_sha256: Option<String>,
    pub model_config: ModelConfigRecord,
    pub lora: LoraConfig,
    pub created_unix_seconds: u64,
    pub tensor_count: usize,
    pub parameter_count: usize,
    pub weights_bytes: u64,
    pub weights_sha256: String,
    #[serde(default)]
    pub training: Option<AdapterTrainingState>,
}

impl AdapterMetadata {
    pub fn validate_base_identity(
        &self,
        base_model_sha256: &str,
        tokenizer_sha256: Option<&str>,
    ) -> Result<(), String> {
        if self.base_model_sha256 != base_model_sha256 {
            return Err(format!(
                "adapter base model hash {} does not match checkpoint {base_model_sha256}",
                self.base_model_sha256
            ));
        }
        if let (Some(expected), Some(actual)) = (self.tokenizer_sha256.as_deref(), tokenizer_sha256)
        {
            if expected != actual {
                return Err(format!(
                    "adapter tokenizer hash {expected} does not match tokenizer {actual}"
                ));
            }
        }
        Ok(())
    }
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub fn sha256_file(path: impl AsRef<Path>) -> AdapterResult<String> {
    Ok(sha256_bytes(&fs::read(path)?))
}

/// Builds metadata for a newly created adapter.
pub fn new_adapter_metadata(
    base_model_sha256: String,
    base_checkpoint_identity: Option<String>,
    tokenizer_sha256: Option<String>,
    model_config: &LowRankTransformerConfig,
    lora: LoraConfig,
    adapter: &LoraAdapter,
) -> AdapterMetadata {
    AdapterMetadata {
        format_version: ADAPTER_FORMAT_VERSION,
        base_model_sha256,
        base_checkpoint_identity,
        tokenizer_sha256,
        model_config: ModelConfigRecord::from_config(model_config),
        lora,
        created_unix_seconds: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_secs())
            .unwrap_or(0),
        tensor_count: adapter
            .layers
            .iter()
            .map(|layer| {
                super::lora::TargetModule::ALL
                    .iter()
                    .filter(|target| layer.get(**target).is_some())
                    .count()
                    * 2
            })
            .sum(),
        parameter_count: adapter.parameter_count(),
        weights_bytes: 0,
        weights_sha256: String::new(),
        training: None,
    }
}

fn encode_adapter_weights(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8 + 4 + 8 + values.len() * 4);
    bytes.extend_from_slice(ADAPTER_MAGIC);
    bytes.extend_from_slice(&ADAPTER_BIN_VERSION.to_le_bytes());
    bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn decode_adapter_weights(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 20 || &bytes[..8] != ADAPTER_MAGIC {
        return Err("adapter.bin has an invalid magic header".to_owned());
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().expect("4 bytes"));
    if version != ADAPTER_BIN_VERSION {
        return Err(format!("unsupported adapter.bin version {version}"));
    }
    let count = u64::from_le_bytes(bytes[12..20].try_into().expect("8 bytes")) as usize;
    let expected_len = 20usize
        .checked_add(
            count
                .checked_mul(4)
                .ok_or("adapter weight count overflow")?,
        )
        .ok_or("adapter weight size overflow")?;
    if bytes.len() != expected_len {
        return Err(format!(
            "adapter.bin length mismatch: header declares {expected_len} bytes, got {}",
            bytes.len()
        ));
    }
    let mut values = Vec::with_capacity(count);
    for chunk in bytes[20..].chunks_exact(4) {
        let value = f32::from_le_bytes(chunk.try_into().expect("4 bytes"));
        if !value.is_finite() {
            return Err("adapter.bin contains non-finite weights".to_owned());
        }
        values.push(value);
    }
    Ok(values)
}

/// Saves an adapter checkpoint directory atomically. Refuses to overwrite an
/// existing adapter directory.
pub fn save_lora_adapter(
    directory: impl AsRef<Path>,
    adapter: &LoraAdapter,
    metadata: &AdapterMetadata,
) -> AdapterResult<AdapterMetadata> {
    let directory = directory.as_ref();
    if directory.exists() {
        return Err(format!(
            "refusing to overwrite existing adapter checkpoint {}",
            directory.display()
        )
        .into());
    }
    let values = adapter.values().map_err(|message| message)?;
    if values.len() != metadata.parameter_count {
        return Err(format!(
            "adapter metadata parameter count {} does not match {} weights",
            metadata.parameter_count,
            values.len()
        )
        .into());
    }
    let weights_bytes = encode_adapter_weights(&values);
    let weights_sha256 = sha256_bytes(&weights_bytes);
    let mut metadata = metadata.clone();
    metadata.format_version = ADAPTER_FORMAT_VERSION;
    metadata.model_config = ModelConfigRecord::from_config(&adapter.model_config);
    metadata.lora = adapter.config.clone();
    metadata.tensor_count = adapter
        .layers
        .iter()
        .map(|layer| {
            super::lora::TargetModule::ALL
                .iter()
                .filter(|target| layer.get(**target).is_some())
                .count()
                * 2
        })
        .sum();
    metadata.parameter_count = values.len();
    metadata.weights_bytes = weights_bytes.len() as u64;
    metadata.weights_sha256 = weights_sha256;

    let parent = directory
        .parent()
        .ok_or("adapter checkpoint path has no parent directory")?;
    fs::create_dir_all(parent)?;
    let name = directory
        .file_name()
        .and_then(|value| value.to_str())
        .ok_or("adapter checkpoint directory name is not valid UTF-8")?;
    let staging = parent.join(format!(".{name}.tmp-{}", std::process::id()));
    if staging.exists() {
        fs::remove_dir_all(&staging)?;
    }
    fs::create_dir(&staging)?;
    let result = (|| -> AdapterResult<()> {
        {
            let mut file = File::create(staging.join("adapter.bin"))?;
            file.write_all(&weights_bytes)?;
            file.sync_all()?;
        }
        {
            let mut file = File::create(staging.join("adapter.json"))?;
            serde_json::to_writer_pretty(&mut file, &metadata)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
        }
        fs::rename(&staging, directory)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result?;
    Ok(metadata)
}

/// Loads an adapter checkpoint onto `device`. Validates magic/version/checksum/
/// shapes and, when supplied, model-config compatibility.
pub fn load_lora_adapter(
    directory: impl AsRef<Path>,
    expected_model_config: Option<&LowRankTransformerConfig>,
    device: &Device,
) -> AdapterResult<(LoraAdapter, AdapterMetadata)> {
    let directory = directory.as_ref();
    let metadata: AdapterMetadata =
        serde_json::from_slice(&fs::read(directory.join("adapter.json"))?)?;
    if metadata.format_version != ADAPTER_FORMAT_VERSION {
        return Err(format!(
            "unsupported adapter format version {}",
            metadata.format_version
        )
        .into());
    }
    let weights_bytes = fs::read(directory.join("adapter.bin"))?;
    let actual_sha = sha256_bytes(&weights_bytes);
    if actual_sha != metadata.weights_sha256 {
        return Err(format!(
            "adapter weights checksum mismatch: expected {}, got {actual_sha}",
            metadata.weights_sha256
        )
        .into());
    }
    let model_config = metadata.model_config.to_config();
    model_config
        .validate()
        .map_err(|error| format!("adapter model config is invalid: {error}"))?;
    if let Some(expected) = expected_model_config {
        if expected != &model_config {
            return Err("adapter model config does not match the base checkpoint".into());
        }
    }
    let values = decode_adapter_weights(&weights_bytes).map_err(|message| message)?;
    if values.len() != metadata.parameter_count {
        return Err(format!(
            "adapter metadata parameter count {} does not match {} weights",
            metadata.parameter_count,
            values.len()
        )
        .into());
    }
    let mut adapter =
        LoraAdapter::new(metadata.lora.clone(), model_config, device).map_err(|message| message)?;
    if adapter.parameter_count() != values.len() {
        return Err(format!(
            "adapter shape/config parameter count {} does not match {} weights",
            adapter.parameter_count(),
            values.len()
        )
        .into());
    }
    adapter
        .set_values(&values, device)
        .map_err(|message| message)?;
    Ok((adapter, metadata))
}

/// Writes a copy of `metadata` back into an existing adapter directory without
/// touching `adapter.bin`, used to persist training progress/resume state.
pub fn update_adapter_metadata(
    directory: impl AsRef<Path>,
    metadata: &AdapterMetadata,
) -> AdapterResult<()> {
    let directory = directory.as_ref();
    let path = directory.join("adapter.json");
    let temporary = directory.join(format!(".adapter.json.tmp-{}", std::process::id()));
    {
        let mut file = File::create(&temporary)?;
        serde_json::to_writer_pretty(&mut file, metadata)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
    }
    fs::rename(&temporary, &path)?;
    Ok(())
}

fn numbered_checkpoint_dirs(
    directory: &Path,
    prefix: &str,
) -> AdapterResult<Vec<(usize, PathBuf)>> {
    let mut checkpoints = Vec::new();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let Some(suffix) = name.strip_prefix(prefix) else {
            continue;
        };
        let digits = suffix
            .chars()
            .take_while(|ch| ch.is_ascii_digit())
            .collect::<String>();
        if digits.is_empty() {
            continue;
        }
        let remainder = &suffix[digits.len()..];
        if !remainder.is_empty() && !remainder.starts_with('_') {
            continue;
        }
        if let Ok(step) = digits.parse::<usize>() {
            checkpoints.push((step, path));
        }
    }
    checkpoints.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    Ok(checkpoints)
}

/// Removes old numbered checkpoints under `directory`, keeping the `keep`
/// highest-step directories. Returns the removed paths. Directories with
/// unrelated names or non-numeric suffixes are left untouched.
pub fn retain_latest_checkpoints(
    directory: impl AsRef<Path>,
    prefix: &str,
    keep: usize,
) -> AdapterResult<Vec<PathBuf>> {
    let directory = directory.as_ref();
    if !directory.is_dir() {
        return Ok(Vec::new());
    }
    let checkpoints = numbered_checkpoint_dirs(directory, prefix)?;
    let remove_count = checkpoints.len().saturating_sub(keep);
    let mut removed = Vec::with_capacity(remove_count);
    for (_, path) in checkpoints.into_iter().take(remove_count) {
        fs::remove_dir_all(&path)?;
        removed.push(path);
    }
    Ok(removed)
}

pub fn latest_adapter_checkpoint(output_dir: impl AsRef<Path>) -> AdapterResult<PathBuf> {
    let adapters_dir = output_dir.as_ref().join("adapters");
    numbered_checkpoint_dirs(&adapters_dir, "adapter-")?
        .pop()
        .map(|(_, path)| path)
        .ok_or_else(|| format!("no adapter checkpoints found in {}", adapters_dir.display()).into())
}
