use std::{
    collections::HashSet,
    error::Error,
    fs::{self, OpenOptions},
    io::{BufWriter, IsTerminal, Write},
    path::{Path, PathBuf},
    process::Command,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param, ParamGroup, ParamId},
    optim::{AdamWConfig, GradientsParams, ModuleOptimizer},
    prelude::*,
    tensor::{Gradients, Int},
};
use octox::{
    data::wiki::{DatasetSplit, PAD_ID, SPLIT_SEED, VOCAB_SIZE, load_dataset, load_manifest},
    lowrank_offload::{CpuAdamW, OffloadedLowRankModel, min_block_vram_budget_bytes},
    models::transformer::{
        MatrixKernel, OctonionTransformer, OctonionTransformerConfig,
        load_transformer_checkpoint_with_matrix_kernel,
    },
    training::TokenWeightedLoss,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const BATCH_SIZE: usize = 8;
const MAX_BATCH_SIZE: usize = 64;
pub(crate) const D_MODEL: usize = 2048;
pub(crate) const HEADS: usize = 32;
pub(crate) const D_FF: usize = 8192;
pub(crate) const LAYERS: usize = 4;
const DEFAULT_UPDATES: usize = 500;
const MAX_UPDATES: usize = 5_000;
const MAX_EPOCHS: usize = 100;
pub(crate) const SEQUENCE_LENGTH: usize = 128;
const VALIDATION_BATCH_SIZE: usize = 8;
const VALIDATION_SAMPLE_SEED: u64 = SPLIT_SEED ^ 0x6f63_746f_785f_7661;
const DEFAULT_VALIDATION_INTERVAL: usize = 250;
const DEFAULT_VALIDATION_BATCHES: usize = 32;
const DEFAULT_LEARNING_RATE: f64 = 0.003;
const DEFAULT_WARMUP_STEPS: usize = 100;
const DEFAULT_MIN_LR_RATIO: f64 = 0.1;
const DEFAULT_GRAD_CLIP: f32 = 1.0;
const DEFAULT_BETA_2: f32 = 0.95;
const DEFAULT_WEIGHT_DECAY: f64 = 0.1;
const DEFAULT_SEED: u64 = 0x6c_2026_12_19;

pub(crate) type AppResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

// Training executable modules. `include!` keeps the existing private item namespace
// intact while separating the CLI, runtime, persistence, evaluation, and training flow.
include!("octox_train/options.rs");
include!("octox_train/optimizer.rs");
include!("octox_train/cli.rs");
include!("octox_train/dataset.rs");
include!("octox_train/progress.rs");
include!("octox_train/runtime.rs");
include!("octox_train/metrics.rs");
include!("octox_train/checkpoint.rs");
include!("octox_train/evaluation.rs");
include!("octox_train/batching.rs");
include!("octox_train/offload_run.rs");
include!("octox_train/run.rs");

fn main() {
    if let Err(error) = run() {
        eprintln!("octox_train failed: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
include!("octox_train/tests.rs");
