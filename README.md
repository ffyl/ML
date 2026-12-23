# OctoX

**OctoX** is an experimental decoder-only language model implemented in Rust with Burn and CubeCL. Its defining experiment is an Octonion linear layer: selected dense projections are represented by structured eight-component weights. The project studies the trade-off between parameterization, GPU execution, memory use, and language-model quality.

OctoX is not yet a production coding assistant. The current model performs causal next-token generation; it has not completed instruction tuning or a comprehensive coding/reasoning evaluation.

## Project status

- Unified **Ratatui Model Studio** in the `octox` binary.
- CUDA training with custom Octonion forward and backward operations.
- CUDA CubeCL kernels with an optional cuBLAS GEMM fast path.
- Deterministic training, validation, checkpoint save/resume, best-checkpoint tracking, and retention.
- Live training monitor, checkpoint manager, and inference playground.
- Hugging Face mixed-corpus preparation and checksummed tokenizer/dataset artifacts.
- Inference-only package export and verification.

The repository is actively experimental. Training and inference are usable, but output quality is still limited and repetitive. No speed or quality advantage over an equivalent dense Transformer has been established.

## Architecture

The current trainer configuration is:

| Component | Configuration |
|---|---:|
| Architecture | Decoder-only Transformer |
| Layers | 4 |
| Model width | 2,048 |
| Feed-forward width | 8,192 |
| Attention heads | 32 |
| Context / sequence length | 128 |
| Vocabulary | 8,192 |
| Embeddings | Tied by default |
| Trainable parameters | 42,223,616 with tied embeddings |

The model uses learned token and position embeddings, pre-RMSNorm blocks, causal scaled dot-product attention, GELU feed-forward layers, residual connections, a final RMSNorm, and a language-model head. QKV, attention-output, and FFN projections use Octonion linear layers. The output head remains dense.\n\nAn optional sparse **Top-1 MoE** mode replaces the FFN computation in selected later layers with a router and multiple Octonion FFN experts. The existing FFN is expert 0; additional experts are independent trainable modules. Each token is dispatched to only its highest-scoring expert, and a load-balancing auxiliary loss is added to the training objective. The default experiment uses four experts in the last two layers (`--moe --moe-experts 4 --moe-start-layer 2`). The model studio reports both total parameters and active parameters per token. Dense mode remains the default and is used when MoE is disabled. RAM offload is not enabled by this initial MoE implementation; expert parameters currently reside on the selected compute device.

An Octonion layer stores its trainable weights as:

```text
w ∈ R[8, out_groups, in_groups]
```

For input features divisible by eight, the structured layer uses one eight-component weight per input/output group pair:

```text
Octonion parameters = 8 × (D_in / 8) × (D_out / 8)
                   = D_in × D_out / 8
```

The equivalent dense operator may be denoted by `W = [w_ij]`; this is not the physical trainable tensor. The parameter reduction is structural and does not imply an 8× speedup. See [ARCHITECTURE.md](ARCHITECTURE.md) and [MATHEMATICAL_DERIVATION.md](MATHEMATICAL_DERIVATION.md).

## Requirements

- Linux.
- Rust toolchain with Edition 2024 support.
- NVIDIA GPU, CUDA Toolkit, and a compatible NVIDIA driver.
- Python 3 for building the optional Hugging Face corpus.
- Enough GPU memory for the selected model, batch size, sequence length, optimizer, and activations. Actual requirements depend on the configuration and kernel.

The project pins Burn 0.22.1, CubeCL 0.11.4, cudarc 0.19.10, and related dependencies in `Cargo.lock`. Local CubeCL patches under `vendor/` are intentional and required by this repository.

### CUDA 13.5 compatibility note

The verified development environment uses CUDA Toolkit 13.5.79. With cudarc 0.19.10, build commands in that environment use `CUDARC_CUDA_VERSION=13040` to select CUDA 13.4 bindings. This is a build compatibility override, not a claim that cudarc 0.19.10 natively supports CUDA 13.5.

## Build and launch

Build the main application:

```bash
CUDARC_CUDA_VERSION=13040 cargo build --release --locked --bin octox
```

Launch Model Studio:

```bash
target/release/octox
```

The main menu is a Ratatui terminal interface. It stores its UI settings in `target/octox_tui.json`.

### Model Studio controls

| Key | Action |
|---|---|
| ↑ / ↓ | Select a setting |
| Enter | Edit the selected value |
| Space | Toggle the selected option |
| S | Start training |
| A | Attach to an active background training monitor |
| C | Open Checkpoint Manager |
| I | Open Inference Playground |
| Q | Quit Model Studio |

The Training Settings screen displays dataset information, total and active model parameter counts, estimated weight size, MoE controls, and an ETA when a matching previous run is available for calibration. MoE is off by default; enable **Sparse MoE** to configure expert count and the first MoE layer (zero-based).

The Checkpoint Manager shows checkpoint sizes, protects the best-validation checkpoint from manual deletion, and supports refresh and confirmed deletion. The Inference Playground lets you select a run and checkpoint and generate text with greedy decoding. It is raw causal generation, not an instruction-tuned chat interface.

## Dataset

The current Rust pretraining corpus builder is `scripts/prepare_dataset.py`. It streams selected Hugging Face datasets, filters and deduplicates records, writes a raw corpus and provenance metadata, then invokes `octox_data prepare-custom` to train a ByteLevel BPE tokenizer and create checksummed binary artifacts.

The target mixture covers:

- Rust source code and Rust tasks/explanations.
- Other programming languages.
- Linux, shell, and administration material.
- English educational text and conversations.
- Russian conversations and other languages.

The verified 20,000-document pilot was built with the following command:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r scripts/requirements-dataset.txt

CUDARC_CUDA_VERSION=13040 cargo build --release --locked --bin octox_data

python scripts/prepare_dataset.py \
  --max-docs 20000 \
  --min-docs 10000 \
  --output data/octox_rust_pilot_v2
```

The processed dataset is written to:

```text
data/octox_rust_pilot_v2/processed
```

Verified pilot contents:

| Split | Documents | Tokens (including boundaries) |
|---|---:|---:|
| Train | 19,000 | 11,148,124 |
| Validation | 1,000 | 573,445 |
| Vocabulary | — | 8,192 |

The training split contains 11,110,124 content tokens; validation contains 571,445 content tokens. The dataset uses sequence length 128. The pilot's observed category proportions are approximately 27.8% Rust code, 5.6% Rust instruction, 16.7% other code, 16.7% Linux, 16.7% English education, 7.8% English conversation, 6.7% Russian conversation, and 2.2% other languages.

Verify an existing dataset without rebuilding it:

```bash
target/release/octox_data verify \
  --input data/octox_rust_pilot_v2/processed
```

Select that exact `processed` directory in Model Studio's **Dataset directory** setting. Dataset preparation can download and stream substantial external corpora; verification does not download or rebuild anything.

For source details, filtering, provenance, and license notes, see [scripts/DATASET_PREPARATION.md](scripts/DATASET_PREPARATION.md).

## Training

The recommended interactive workflow is Model Studio. Set the dataset and output directories, review the training configuration, then press `S`.

The current TUI defaults include batch size 16, one epoch, learning rate 0.001, warmup 500 steps, validation interval 1,000 steps, 32 validation batches, tied embeddings, balanced activation checkpointing, and the `dense_fp16_cublas` forward kernel. These are starting settings, not universal recommendations. The selected dataset, model, batch, and kernel determine memory use and training duration.

The training engine is also available as a command-line interface through `octox` or the standalone `octox_train` binary. Example:

```bash
CUDARC_CUDA_VERSION=13040 cargo build --release --locked --bin octox_train

CUDARC_CUDA_VERSION=13040 target/release/octox_train \
  --data-dir data/octox_rust_pilot_v2/processed \
  --output-dir target/octox_rust_pilot_run \
  --epochs 1 \
  --batch-size 16 \
  --lr 0.001 \
  --warmup-steps 500 \
  --validation-interval 1000 \
  --validation-batches 32 \
  --seed 12345 \
  --tie-weights \
  --gradient-checkpointing balanced
```

Use either `--updates N` for a fixed number of optimizer updates or `--epochs N` for complete passes through the training windows; do not combine them. Use a new output directory for a new run. Resume from a checkpoint with `--resume-from CHECKPOINT_DIR` and a new output directory.

The TUI's live monitor reports step and epoch progress, throughput, loss, validation loss, RAM, process RSS, VRAM samples, and ETA. Press `Q` in the monitor to detach; the training process continues in the background and can be reattached with `A`.

## Inference and model packages

The Inference Playground loads a checkpoint and its matching dataset tokenizer, validates vocabulary and special-token IDs, and performs greedy decoding without initializing Autodiff or optimizer state.

For a portable inference-only package, build the package and generation utilities:

```bash
CUDARC_CUDA_VERSION=13040 cargo build --release --locked \
  --bin octox_package --bin octox_generate
```

Export a package from a checkpoint:

```bash
target/release/octox_package export \
  --checkpoint target/octox_rust_pilot_run/checkpoint-001000 \
  --tokenizer data/octox_rust_pilot_v2/processed/tokenizer.json \
  --output target/octox_release

target/release/octox_package verify --package target/octox_release

target/release/octox_generate \
  --package target/octox_release \
  --prompt "fn main() {" \
  --max-new-tokens 48
```

Use the actual checkpoint directory created by your run. The package contains model weights, tokenizer, and a checksummed release manifest; it does not contain the training corpus or optimizer state.

## Supporting tools

The main interface is `octox`. Additional binaries provide focused workflows:

| Binary | Purpose |
|---|---|
| `octox_data` | Prepare and verify dataset artifacts |
| `octox_train` | Standalone training engine / automation |
| `octox_compare` | Compare generation from multiple checkpoints |
| `octox_package` | Export and verify inference packages |
| `octox_generate` | Generate text from a verified package |
| `octox_parity` | CUDA versus CPU-reference parity check |

Octonion benchmark binaries are also retained for kernel and scaling experiments:

- `octonion_cublas_bench`
- `octonion_forward_bench`
- `octonion_scaling_bench`
- `octonion_stability_bench`
- `octonion_training_bench`

Build every binary with `CUDARC_CUDA_VERSION=13040 cargo build --release --locked --bins`.

## Tests and formatting

Run formatting and the main application tests:

```bash
cargo fmt --all -- --check
CUDARC_CUDA_VERSION=13040 cargo test --locked --bin octox
```

CUDA-specific integration tests and benchmark binaries require a working CUDA environment. A successful build alone does not establish model quality or benchmark performance.

## Repository layout

```text
src/
  bin/
    octox.rs                 Ratatui Model Studio
    octox_train.rs           Training engine and its modules
    octox_data.rs            Dataset preparation and verification
    octox_generate.rs        Package-based generation
    octox_package.rs         Inference package export/verification
    octox_compare.rs         Checkpoint generation comparison
    octox_parity.rs          CUDA parity utility
    octonion_*_bench.rs      Kernel and scaling benchmarks
  cuda/                      cuBLAS integration
  data/                      Dataset loading and preprocessing
  layers/                    Octonion layer implementations
  models/                    Transformer, generation, release package
  octonion.rs                Cayley–Dickson reference algebra
  training.rs                Training utilities
tests/                       Algebra, CUDA, training, and data tests
scripts/                     Mixed-corpus preparation and LR preflight
reference/python/             Mathematical reference implementation
vendor/                       Pinned local CubeCL patches
```

## Limitations

- Generation quality is currently limited and may be repetitive.
- The current corpus is a pretraining corpus, not a supervised instruction-tuning dataset.
- Reliable instruction following, reasoning, mathematics, and coding-task performance have not been established.
- No equal-budget dense Transformer comparison demonstrates an Octonion speed or quality advantage.
- RAM offload for MoE experts is not yet implemented; all experts are currently resident on the compute device.\n- Quantized inference, a production serving stack, and a dedicated SFT pipeline are not yet provided.
- Dataset source licenses and provenance must be reviewed before redistributing derived datasets or model weights.

## Technical notes

- [Architecture](ARCHITECTURE.md)
- [Mathematical derivation](MATHEMATICAL_DERIVATION.md)
- [Dataset preparation](scripts/DATASET_PREPARATION.md)
- [Production baseline](PRODUCTION_BASELINE.md)
- [Production roadmap](PRODUCTION_ROADMAP.md)
- [Changelog](CHANGELOG.md)
- [Release notes](RELEASE_NOTES.md)
