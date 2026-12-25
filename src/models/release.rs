use std::{
    error::Error,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use burn::{
    module::{Module, ModuleVisitor, Param},
    prelude::{Device, Tensor},
    tensor::Bool,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;

use crate::data::wiki::{BOS_ID, EOS_ID, PAD_ID};

use super::{
    generation::InferenceRunConfig,
    transformer::{LowRankTransformer, LowRankTransformerConfig},
};

const RELEASE_FORMAT_VERSION: u32 = 1;
const MODEL_FILE: &str = "model.bpk";
const TOKENIZER_FILE: &str = "tokenizer.json";
const MANIFEST_FILE: &str = "release.json";

type ReleaseResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ReleaseManifest {
    pub format_version: u32,
    pub model_file: String,
    pub model_sha256: String,
    pub tokenizer_file: String,
    pub tokenizer_sha256: String,
    pub checkpoint_identity: String,
    pub checkpoint_step: usize,
    pub run: InferenceRunConfig,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
}

pub struct LoadedRelease {
    pub model: LowRankTransformer,
    pub tokenizer: Tokenizer,
    pub manifest: ReleaseManifest,
    pub artifact_dir: PathBuf,
    pub model_parameter_tensor_count: usize,
}

pub struct VerifiedRelease {
    pub tokenizer: Tokenizer,
    pub manifest: ReleaseManifest,
    pub artifact_dir: PathBuf,
}

/// Exports an inference-only directory. The destination must not already exist.
pub fn export_release_package(
    checkpoint_dir: impl AsRef<Path>,
    tokenizer_path: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
) -> ReleaseResult<ReleaseManifest> {
    let checkpoint_dir = checkpoint_dir.as_ref().canonicalize()?;
    let tokenizer_path = tokenizer_path.as_ref().canonicalize()?;
    let output_dir = output_dir.as_ref();
    if output_dir.exists() {
        return Err(format!("output already exists: {}", output_dir.display()).into());
    }
    let run_path = checkpoint_dir
        .parent()
        .ok_or("checkpoint directory has no run directory")?
        .join("run.json");
    let run: InferenceRunConfig = serde_json::from_slice(&fs::read(run_path)?)?;
    let model_path = checkpoint_dir.join(MODEL_FILE);
    if !model_path.is_file() {
        return Err(format!("model checkpoint is missing: {}", model_path.display()).into());
    }
    let checkpoint_name = checkpoint_dir
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or("checkpoint directory name is not valid UTF-8")?;
    let checkpoint_step = checkpoint_name
        .strip_prefix("checkpoint-")
        .ok_or("checkpoint directory must be named checkpoint-NNNNNN")?
        .parse::<usize>()?;
    if checkpoint_step > run.max_updates {
        return Err("checkpoint step exceeds the configured update target".into());
    }
    let tokenizer = Tokenizer::from_file(&tokenizer_path)?;
    if tokenizer.get_vocab_size(true) != run.vocab_size {
        return Err("tokenizer vocabulary does not match checkpoint configuration".into());
    }
    for (token_id, token) in [
        (PAD_ID, "<|octox_pad|>"),
        (BOS_ID, "<|octox_bos|>"),
        (EOS_ID, "<|octox_eos|>"),
    ] {
        if tokenizer.token_to_id(token) != Some(token_id) {
            return Err(format!("tokenizer special token {token} has an unexpected ID").into());
        }
    }

    let tokenizer_sha256 = sha256_file(&tokenizer_path)?;
    if run
        .tokenizer_sha256
        .as_ref()
        .is_some_and(|expected| expected != &tokenizer_sha256)
    {
        return Err("tokenizer checksum does not match checkpoint run metadata".into());
    }
    let model_sha256 = sha256_file(&model_path)?;
    let checkpoint_identity = run.run_id.as_ref().map_or_else(
        || format!("{}#step-{checkpoint_step:06}", checkpoint_dir.display()),
        |run_id| format!("{run_id}#step-{checkpoint_step:06}"),
    );
    let manifest = ReleaseManifest {
        format_version: RELEASE_FORMAT_VERSION,
        model_file: MODEL_FILE.to_owned(),
        model_sha256,
        tokenizer_file: TOKENIZER_FILE.to_owned(),
        tokenizer_sha256,
        checkpoint_identity,
        checkpoint_step,
        run,
        pad_token_id: PAD_ID,
        bos_token_id: BOS_ID,
        eos_token_id: EOS_ID,
    };

    let parent = output_dir.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let temporary_dir = parent.join(format!(".octox-release-{}-{nonce}.tmp", std::process::id()));
    fs::create_dir(&temporary_dir)?;
    let write_result = (|| -> ReleaseResult<()> {
        fs::copy(&model_path, temporary_dir.join(MODEL_FILE))?;
        fs::copy(&tokenizer_path, temporary_dir.join(TOKENIZER_FILE))?;
        let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
        fs::write(temporary_dir.join(MANIFEST_FILE), manifest_bytes)?;
        if sha256_file(temporary_dir.join(MODEL_FILE))? != manifest.model_sha256
            || sha256_file(temporary_dir.join(TOKENIZER_FILE))? != manifest.tokenizer_sha256
        {
            return Err("copied release artifact checksum mismatch".into());
        }
        fs::rename(&temporary_dir, output_dir)?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_dir_all(&temporary_dir);
    }
    write_result?;
    Ok(manifest)
}

/// Loads and verifies a release directory, including its model tensors and tokenizer IDs.
pub fn load_release_package(
    artifact_dir: impl AsRef<Path>,
    device: &Device,
) -> ReleaseResult<LoadedRelease> {
    let verified = verify_release_package(artifact_dir)?;
    let manifest = verified.manifest;
    let tokenizer = verified.tokenizer;
    let artifact_dir = verified.artifact_dir;
    let model_path = artifact_dir.join(MODEL_FILE);
    let model_config = LowRankTransformerConfig {
        vocab_size: manifest.run.vocab_size,
        d_model: manifest.run.d_model,
        n_heads: manifest.run.heads,
        seq_len: manifest.run.sequence_length,
        d_ff: manifest.run.d_ff,
        n_layers: manifest.run.layers,
        pad_token_id: manifest.run.pad_token_id as usize,
        tie_weights: manifest.run.tie_weights,
        moe_enabled: manifest.run.moe_enabled,
        moe_experts: manifest.run.moe_experts,
        moe_start_layer: manifest.run.moe_start_layer,
    };
    model_config.validate()?;
    if manifest.run.matrix_kernel != "lowrank" {
        return Err(format!(
            "release uses unsupported matrix kernel '{}'; only LowRank is supported",
            manifest.run.matrix_kernel
        )
        .into());
    }
    let model = super::transformer::load_transformer_checkpoint(
        &model_path,
        model_config,
        device,
        manifest.run.model_record_version,
        manifest.run.lowrank_rank,
    )?;
    let model_parameter_tensor_count = validate_finite_parameters(&model)?;
    Ok(LoadedRelease {
        model,
        tokenizer,
        manifest,
        artifact_dir,
        model_parameter_tensor_count,
    })
}

/// Verifies package metadata, checksums, and tokenizer identity without initializing CUDA.
pub fn verify_release_package(artifact_dir: impl AsRef<Path>) -> ReleaseResult<VerifiedRelease> {
    let artifact_dir = artifact_dir.as_ref().canonicalize()?;
    let manifest: ReleaseManifest =
        serde_json::from_slice(&fs::read(artifact_dir.join(MANIFEST_FILE))?)?;
    if manifest.format_version != RELEASE_FORMAT_VERSION {
        return Err(format!(
            "unsupported release format version {}",
            manifest.format_version
        )
        .into());
    }
    if manifest.model_file != MODEL_FILE || manifest.tokenizer_file != TOKENIZER_FILE {
        return Err("release manifest contains unsupported artifact paths".into());
    }
    if manifest.run.pad_token_id != manifest.pad_token_id {
        return Err("release PAD token ID does not match model run configuration".into());
    }
    let model_path = artifact_dir.join(MODEL_FILE);
    let tokenizer_path = artifact_dir.join(TOKENIZER_FILE);
    if sha256_file(&model_path)? != manifest.model_sha256 {
        return Err("release model checksum mismatch".into());
    }
    if sha256_file(&tokenizer_path)? != manifest.tokenizer_sha256 {
        return Err("release tokenizer checksum mismatch".into());
    }
    let tokenizer = Tokenizer::from_file(tokenizer_path)?;
    if tokenizer.get_vocab_size(true) != manifest.run.vocab_size {
        return Err("release tokenizer vocabulary does not match model configuration".into());
    }
    if manifest
        .run
        .tokenizer_sha256
        .as_ref()
        .is_some_and(|expected| expected != &manifest.tokenizer_sha256)
    {
        return Err("release tokenizer checksum does not match run metadata".into());
    }
    let model_config = LowRankTransformerConfig {
        vocab_size: manifest.run.vocab_size,
        d_model: manifest.run.d_model,
        n_heads: manifest.run.heads,
        seq_len: manifest.run.sequence_length,
        d_ff: manifest.run.d_ff,
        n_layers: manifest.run.layers,
        pad_token_id: manifest.run.pad_token_id as usize,
        tie_weights: manifest.run.tie_weights,
        moe_enabled: manifest.run.moe_enabled,
        moe_experts: manifest.run.moe_experts,
        moe_start_layer: manifest.run.moe_start_layer,
    };
    model_config.validate()?;
    for (token_id, token) in [
        (manifest.pad_token_id, "<|octox_pad|>"),
        (manifest.bos_token_id, "<|octox_bos|>"),
        (manifest.eos_token_id, "<|octox_eos|>"),
    ] {
        if tokenizer.token_to_id(token) != Some(token_id) {
            return Err(format!("release token {token} ID mismatch").into());
        }
    }
    Ok(VerifiedRelease {
        tokenizer,
        manifest,
        artifact_dir,
    })
}

fn validate_finite_parameters(model: &LowRankTransformer) -> ReleaseResult<usize> {
    #[derive(Default)]
    struct FiniteVisitor {
        all_finite: Option<Tensor<1, Bool>>,
        count: usize,
    }
    impl ModuleVisitor for FiniteVisitor {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            let finite = param.val().is_finite().all();
            self.all_finite = Some(match self.all_finite.take() {
                Some(previous) => previous.bool_and(finite),
                None => finite,
            });
            self.count += 1;
        }
    }

    let mut visitor = FiniteVisitor::default();
    model.visit(&mut visitor);
    if visitor.count == 0 {
        return Err("release model has no floating-point parameters".into());
    }
    let finite = visitor
        .all_finite
        .ok_or("release parameter check produced no result")?
        .int()
        .try_into_data()?
        .try_to_vec::<i32>()?
        .first()
        .copied()
        .ok_or("release parameter check returned no scalar")?;
    if finite == 0 {
        return Err("release model contains non-finite parameters".into());
    }
    Ok(visitor.count)
}

fn sha256_file(path: impl AsRef<Path>) -> ReleaseResult<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}
