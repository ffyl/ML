# OctoX

**OctoX** is an experimental decoder-only language model written in Rust with Burn,
CubeCL, and CUDA. Every transformer projection is a **LowRank** factorized linear layer;
the dense weight matrix is never materialized. The project covers pretraining with
AdamW or Muon, LoRA supervised fine-tuning, LoRA DPO post-training, and inference with
KV cache, an MTP head, and SpeCache speculative decoding.

OctoX is not a production coding assistant. Generation quality is still experimental,
and no equal-budget comparison against a dense Transformer establishes a speed or
quality advantage.

## Stack

| Component | Implementation |
|---|---|
| Model | Decoder-only Transformer, 4 layers, `d_model=2048`, 32 heads, `d_ff=8192`, vocab 8192 |
| Projections | LowRank `W = B A`, `A:[rank, in]`, `B:[out, rank]`; default rank `min(d_model, 64)` |
| Precision | BF16 matrix-kernel operands, FP32 accumulation, result cast back to input dtype |
| Attention | Tiled causal online-softmax (FlashAttention-style), default tile size 64 |
| Optimizers | AdamW (default) or Muon on LowRank A/B factors with AdamW for embeddings/norms/head |
| CPU offload | FP32 CPU-RAM master weights + `CpuAdamW`, bounded LRU GPU factor cache, pinned double-buffered transfers |
| MoE | Optional sparse Top-1 MoE in later layers with auxiliary load-balancing loss |
| SFT | Frozen base + trainable LoRA on Q/K/V/O and FFN projections, adapter merge |
| DPO | Frozen base reference vs LoRA policy, exact DPO loss on masked response tokens |
| Inference | KV cache, MTP head, SpeCache speculative decoding, adapter-aware greedy generation |
| Checkpoints | Deterministic save/resume, best-checkpoint tracking; latest two SFT/DPO checkpoints retained |

Embeddings, RMSNorm parameters, MoE routers, and the LM head remain dense or scalar
parameters; all attention and FFN matrix projections are LowRank. The model uses learned
token and positional embeddings, pre-RMSNorm blocks, GELU feed-forward layers, residual
connections, a final RMSNorm, and a bias-free language-model head.

LowRank stores two trainable factors instead of a dense matrix:

```text
A ∈ R[rank, in_features]
B ∈ R[out_features, rank]
y = (x A^T) B^T          # dense W = B A is never constructed
parameters = rank × (in_features + out_features)
```

The forward path casts operands to BF16, accumulates in FP32, and casts the result back
to the input dtype so norms, residuals, and losses stay in FP32. The tiled attention
kernel processes bounded query/key tiles with online softmax and supports a
`query_start` offset for cached incremental decoding; the full
`[batch, heads, seq, seq]` score matrix is not materialized.

See [ARCHITECTURE.md](ARCHITECTURE.md) for module-level details.

## Requirements

- Linux.
- Rust toolchain with Edition 2024 support.
- NVIDIA GPU (developed on Ada / RTX 4060 with 8 GB VRAM), CUDA Toolkit and driver.
- Python 3 for building the optional Hugging Face corpus.
- Enough GPU memory for the selected model, batch size, sequence length, optimizer, and
  activations.

Dependencies are pinned in `Cargo.lock` (Burn 0.22.1, CubeCL 0.11.4, cudarc 0.19.10,
and local patches under `vendor/`).

### CUDA 13.5 compatibility note

The development environment uses CUDA Toolkit 13.5. With cudarc 0.19.10, build commands
use `CUDARC_CUDA_VERSION=13040` to select CUDA 13.4 bindings. This is a build
compatibility override, not native CUDA 13.5 support in cudarc.

## Build and launch

```bash
CUDARC_CUDA_VERSION=13040 cargo build --release --locked --bin octox
target/release/octox
```

`octox` opens the Ratatui **Model Studio**. Settings are stored in
`target/octox_tui.json`. The main menu exposes pretraining, SFT, checkpoint management,
and inference. Subcommands are also available:

```bash
target/release/octox --help
target/release/octox sft --help
target/release/octox sft dpo --help
target/release/octox generate --help
```

### Model Studio controls

Model Studio keeps the terminal background transparent and supports both keyboard
shortcuts and mouse control: click rows to select them, click the on-screen buttons to
run actions, and use the mouse wheel to scroll lists. Button bars stretch across the
full window width. The current selection is shown as a full-row highlight, and the
focused button has a bright red fill and border. The Inference Playground uses a plain
CLI-style transcript and prompt; mouse capture is paused there so you can drag-select
and copy output with your terminal, and scroll with ↑/↓, PgUp/PgDn, Home/End.

| Key | Action |
|---|---|
| Tab / Shift+Tab | Move focus between the list or input and each button (window-style) |
| ← / → | Move focus between buttons (or toggle the selected option on the list) |
| ↑ / ↓, PgUp / PgDn, Home / End | Select a group, setting, or list row when the list has focus |
| Enter | Open the selected settings group; edit/toggle a setting; activate the focused button |
| Esc | Return from a settings group to the group list; close a dialog or screen |
| Space | Toggle the selected option inside a settings group or activate the focused button |
| S | Start training |
| A | Attach to an active background training monitor |
| C | Open Checkpoint Manager |
| I | Open Inference Playground |
| L | Open SFT LoRA Training |
| Q | Quit Model Studio / detach from the training monitor |

Pretraining and SFT settings are split into groups. Select a group on the main screen
and press Enter to open it; edit its parameters, then use the **Prev group**, **All groups
(Esc)**, and **Next group** buttons (or Esc) to move to another group. The selected
parameter's help panel shows its description, current value, and expected input; the same
expected-input hint appears inside the edit dialog.

Text fields in edit dialogs and the Inference prompt accept characters only while their
input has focus. The edit dialog supports cursor-based editing to fix typos: ←/→ move the
cursor, Home/End jump to the start/end, Backspace/Delete remove a character, Ctrl+U clears
the field, and Ctrl+W deletes the previous word; Tab reaches Apply/Cancel and Enter/Space
activates the focused button. In Inference, Generate/Back also remain available via
Enter/Esc and the highlighted buttons.

The pretraining groups cover dataset/output paths and the stage label; batch size, epochs,
learning rate, warmup, validation, and seed; optimizer and schedule (AdamW/Muon, minimum LR
ratio, gradient clipping, beta2, weight decay and weight-decay exclusions); model dimensions,
heads, FFN size, layers, tied embeddings, and LowRank rank; CPU offload, GPU checkpointing,
activation checkpointing, and VRAM cache; and sparse MoE controls. The SFT groups cover base
checkpoint, tokenizer, JSONL files, output/resume paths; steps, batch size, sequence length,
optimizer, validation/saving, and MoE auxiliary loss options; and LoRA rank, alpha, dropout,
targets, and layers. Edit dialogs, checkpoint confirmations, checkpoint management,
inference generation, and the training monitor all provide clickable buttons alongside their
keyboard shortcuts.

Settings that would break training are blocked in the TUI before they are saved: Muon with
LowRank CPU offload, non-divisible `d_model`/attention heads, `d_ff != 4 * d_model`,
out-of-range LowRank rank or MoE experts, a MoE start layer outside the model when MoE is
enabled, and invalid numeric ranges are rejected with an explanatory message while the
previous value is kept. Changing `d_model` auto-syncs `d_ff` to `4 * d_model` when the
previous ratio was valid. Training automatically splits the configured batch into
memory-bounded micro-batches and accumulates gradients, so large configurations such as
8 layers with batch 8 at sequence length 512 fit on 8 GiB GPUs without changing the
effective batch size.

The Checkpoint Manager shows checkpoint sizes, protects the best-validation checkpoint
from manual deletion, and supports refresh and confirmed deletion. The Inference
Playground selects a base checkpoint or fine-tuned adapter checkpoint; fine-tuned search
scans the latest checkpoints first, and adapter step names with suffixes are supported.
Generation uses greedy decoding and applies the selected LoRA adapter without modifying
the base checkpoint.

## Dataset

`scripts/prepare_dataset.py` streams selected Hugging Face datasets, filters and
deduplicates records, writes a raw corpus and provenance metadata, then invokes
`octox_data prepare-custom` to train a ByteLevel BPE tokenizer and create checksummed
binary artifacts. Dataset preparation can download substantial external corpora;
verification does not download or rebuild anything.

Example pilot layout already used by the workspace:

```text
data/octox_rust_pilot_v3/
  processed/          # sequence length 128
  processed_256/      # sequence length 256
  processed_512/      # sequence length 512, includes sft_train.jsonl / sft_validation.jsonl
```

Prepare a new corpus:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r scripts/requirements-dataset.txt

CUDARC_CUDA_VERSION=13040 cargo build --release --locked --bin octox_data

python scripts/prepare_dataset.py \
  --max-docs 20000 \
  --min-docs 10000 \
  --output data/octox_rust_pilot_v3
```

Verify an existing dataset:

```bash
target/release/octox_data verify --input data/octox_rust_pilot_v3/processed
```

A prepared dataset directory contains `tokenizer.json`, `train.u32`, `validation.u32`,
`manifest.json`, and `manifest.sha256`. Records remain separated by document boundaries
with BOS/EOS; training windows are shuffled deterministically per epoch, while
validation order is fixed.

## Pretraining

The interactive workflow is Model Studio. For automation use `octox_train` or pass
trainer flags to `octox`:

```bash
CUDARC_CUDA_VERSION=13040 cargo build --release --locked --bin octox_train

target/release/octox_train \
  --data-dir data/octox_rust_pilot_v3/processed \
  --output-dir target/octox_rust_pilot_run \
  --epochs 1 \
  --batch-size 8 \
  --lr 0.003 \
  --warmup-steps 100 \
  --validation-interval 250 \
  --validation-batches 32 \
  --seed 12345 \
  --tie-weights \
  --matrix-kernel lowrank \
  --optimizer adamw
```

Use either `--updates N` or `--epochs N`, not both. Use a new output directory for a new
run; resume with `--resume-from CHECKPOINT_DIR` into a new output directory. Relevant
options:

- `--matrix-kernel lowrank` — the only supported matrix kernel.
- `--optimizer adamw|muon` — AdamW is the default. Muon updates LowRank `A`/`B` factors
  (via Burn's `MuonConfig`); embeddings, norms, routers, and `lm_head` stay on AdamW.
- `--lowrank-rank N` — LowRank factorization rank (default 64).
- `--lowrank-cpu-offload` — keeps FP32 master weights and AdamW state in CPU RAM with a
  bounded LRU GPU factor cache and pinned host transfers; requires `--optimizer adamw`
  (`CpuAdamW`) and is experimental. `OCTOX_OFFLOAD_VRAM_BUDGET_MIB` overrides the GPU
  factor budget.
- `--moe --moe-experts N --moe-start-layer L` — sparse Top-1 MoE from layer `L`.
- `--tie-weights` / `--untie-weights`, `--gradient-checkpointing balanced`.
- `--micro-batch-size N` — accumulate gradients over micro-batches of `N` rows before each
  optimizer step; `0` (default) chooses a size automatically from model dimensions and
  sequence length so the effective `--batch-size` stays unchanged while peak VRAM stays
  bounded. Training logs and `run.json` record the resolved micro-batch size; changing it
  on resume is allowed.

The live monitor reports step/epoch progress, throughput, loss, validation loss, RAM,
process RSS, VRAM samples, and ETA. Press `Q` in the monitor to detach; training keeps
running in the background and can be reattached with `A`.

## SFT + LoRA

SFT keeps the base checkpoint frozen and trains LoRA adapters. JSONL records contain
`instruction` and `output`; `input` and `context` are optional. Prompt/response
formatting is Alpaca-style (`### Context/Instruction/Input/Response`), and loss is
computed only on response tokens after the causal shift.

```bash
target/release/octox sft \
  --base-checkpoint target/octox_run \
  --tokenizer data/octox_rust_pilot_v3/processed_512/tokenizer.json \
  --data data/octox_rust_pilot_v3/processed_512/sft_train.jsonl \
  --validation-data data/octox_rust_pilot_v3/processed_512/sft_validation.jsonl \
  --output target/octox_run_sft \
  --max-steps 20000 \
  --batch-size 8 \
  --lora-rank 8 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --lora-targets all \
  --lora-layers all
```

Key defaults: learning rate `0.0002`, weight decay `0.0`, beta2 `0.999`, grad clip `1.0`,
save every 100 steps, log every 10 steps, validation every 1000 steps. Supported LoRA
target names are `q,k,v,o,ffn_expand,ffn_contract` with aliases `qkv`, `attention`,
`ffn`, and `all`; layers accept indices/ranges such as `0,2-3`. Adapters are saved under
`OUTPUT/adapters/adapter-NNNNNN`, and `--resume ADAPTER_DIR` resumes training. The two
latest `adapter-NNNNNN` checkpoints are retained; older numbered checkpoints are removed.

Merge an adapter into a LowRank base checkpoint:

```bash
target/release/octox sft merge \
  --base-checkpoint target/octox_run \
  --adapter target/octox_run_sft/adapters/adapter-000100 \
  --output target/octox_run_merged
```

CPU-offload paged SFT is not implemented; `--lowrank-cpu-offload` is rejected by SFT.
LoRA merge supports LowRank base checkpoints only.

## DPO post-training

DPO starts from a base checkpoint and LoRA configuration. The base model is the frozen
reference (no adapter); the LoRA adapter is the policy. Preference JSONL records contain
`prompt`, `chosen`, and `rejected`. The loss is exact DPO:

```text
-log sigmoid(beta * ((policy_chosen - policy_rejected)
                   - (ref_chosen - ref_rejected)))
```

where each term is the sum of masked response-token log-probabilities. At initialization
the LoRA B factor is zero, so policy logits equal reference logits and the first-step
loss is `ln(2)`.

```bash
target/release/octox dpo \
  --base-checkpoint target/octox_run \
  --tokenizer data/octox_rust_pilot_v3/processed_512/tokenizer.json \
  --data preferences.jsonl \
  --output target/octox_run_dpo \
  --dpo-beta 0.1 \
  --lora-rank 8 \
  --max-steps 100
```

DPO checkpoints are stored under `OUTPUT/dpo/dpo-NNNNNN`; `--resume` continues from a
numbered DPO checkpoint, and only the two latest `dpo-NNNNNN` checkpoints are kept.

## Inference, KV cache, MTP, and SpeCache

`octox generate` supports base checkpoints, base + LoRA adapter, and verified release
packages:

```bash
target/release/octox generate \
  --checkpoint target/octox_run_sft/adapters/adapter-000100 \
  --tokenizer data/octox_rust_pilot_v3/processed_512/tokenizer.json \
  --adapter target/octox_run_sft/adapters/adapter-000100 \
  --prompt "Explain LowRank in one sentence." \
  --max-new-tokens 48
```

For adapter-only checkpoint paths, the base checkpoint is resolved from adapter metadata;
`--tokenizer` can be supplied explicitly or discovered next to the run.

The inference stack provides:

- **KV cache** — per-layer keys/values with absolute position tracking; incremental
  cached forward matches full-sequence forward.
- **MTP head** — multi-token prediction head reusing the model's output projection (or
  the transposed token embedding when weights are tied) and Final RMSNorm/hidden state.
- **SpeCache** — drafts up to `max_draft_tokens` with the MTP head and verifies the whole
  draft in one cached target forward; mismatches fall back to the target token, so the
  greedy token stream is identical to non-speculative decoding. It is the default path for
  `greedy_generate_with_adapter` (used by the TUI and `octox generate`) with a draft length
  of 4; library entry points are `KvCache`, `MtpHead`, `SpeCache`, and
  `speculative_generate_with_adapter` in `src/models/inference.rs`.

Inference validates the checkpoint configuration, rejects non-LowRank checkpoints for
LowRank-only paths, verifies finite parameters, and validates tokenizer/vocabulary
identity. The Playground performs greedy decoding; the CLI and library generation paths
also support adapters.

### Inference-only packages

```bash
CUDARC_CUDA_VERSION=13040 cargo build --release --locked \
  --bin octox_package --bin octox_generate

target/release/octox_package export \
  --checkpoint target/octox_rust_pilot_run/checkpoint-001000 \
  --tokenizer data/octox_rust_pilot_v3/processed/tokenizer.json \
  --output target/octox_release

target/release/octox_package verify --package target/octox_release

target/release/octox_generate \
  --package target/octox_release \
  --prompt "fn main() {" \
  --max-new-tokens 48
```

The package contains model weights, tokenizer, and a checksummed release manifest; it
does not contain the training corpus or optimizer state.

## Binaries

| Binary | Purpose |
|---|---|
| `octox` | Ratatui Model Studio plus `sft`, `dpo`, `generate`, and trainer CLI |
| `octox_train` | Standalone pretraining engine |
| `octox_sft` | Standalone SFT / DPO / merge CLI |
| `octox_data` | Prepare and verify dataset artifacts |
| `octox_package` | Export and verify inference packages |
| `octox_generate` | Generate text from a checkpoint or verified package |

Build all binaries with:

```bash
CUDARC_CUDA_VERSION=13040 cargo build --release --locked --bins
```

## Tests and formatting

```bash
cargo fmt --all -- --check
CUDARC_CUDA_VERSION=13040 cargo check --locked --tests
CUDARC_CUDA_VERSION=13040 cargo test --locked --lib
CUDARC_CUDA_VERSION=13040 cargo test --locked --bin octox
CUDARC_CUDA_VERSION=13040 cargo test --locked --bin octox_train
CUDARC_CUDA_VERSION=13040 cargo test --locked --test lowrank_module
CUDARC_CUDA_VERSION=13040 cargo test --locked --test sft_lora
CUDARC_CUDA_VERSION=13040 cargo test --locked --test wiki_data
CUDARC_CUDA_VERSION=13040 cargo test --locked --test octox_stage7
CUDARC_CUDA_VERSION=13040 cargo test --locked --test octox_stage8a
```

CUDA tests require a working GPU environment. Look for the focused tests
`layers::tiled_attention::tests` (tiled vs dense causal parity across tile sizes and
`query_start`), `models::inference::tests` (KV-cache and SpeCache greedy parity with and
without LoRA), `sft::cli::dpo_cli_tests`, SFT/DPO retention tests in `tests/sft_lora.rs`,
and the Muon optimizer test in `octox_train`.

## Repository layout

```text
src/
  bin/
    octox.rs               Ratatui Model Studio + CLI dispatch
    octox_train.rs         Pretraining engine (modules under octox_train/)
    octox_sft.rs           SFT / DPO / merge CLI
    octox_data.rs          Dataset preparation and verification
    octox_generate.rs      Checkpoint/package generation
    octox_package.rs       Inference package export/verification
  layers/
    lowrank_module.rs      BF16-operand / FP32-accumulate LowRank projection
    tiled_attention.rs     Tiled causal online-softmax attention
  models/
    transformer.rs         LowRank transformer, checkpoints, cached forward
    inference.rs           KV cache, MTP head, SpeCache speculative decoding
    generation.rs          Adapter-aware greedy generation, inference config
    release.rs             Inference package export/verification
  sft/
    lora.rs                LoRA configuration and adapter modules
    trainer.rs             SFT loop, validation, checkpointing
    dpo.rs                 Preference dataset and DPO training
    adapter.rs             Adapter save/load, checkpoint discovery/retention
    masked_loss.rs         Masked response-token cross-entropy
    merge.rs               Adapter merge into LowRank checkpoint
    dataset.rs             Instruction JSONL encoding/collation
    cli.rs                 SFT/DPO/generate/merge argument parsing
  data/                    Dataset preparation, manifest, tokenizer loading
  lowrank_offload.rs       CPU master store, LRU residency, CpuAdamW
  lowrank_offload_runtime.rs  Offloaded LowRank + MoE training runtime
tests/                     LowRank, SFT/LoRA/DPO, data, and checkpoint tests
scripts/                   Mixed-corpus preparation and dataset notes
vendor/                    Pinned local CubeCL patches
```

Historical design notes from earlier experiments may remain in the repository for
context, but the current implementation is LowRank-only; Octonion kernels and binaries
have been removed.

## Limitations

- Generation quality may be limited and repetitive; instruction following and
  reasoning have not been comprehensively evaluated.
- The provided pilot corpus is primarily pretraining data; SFT requires a suitable
  instruction JSONL, and DPO requires preference pairs.
- CPU-offload training is experimental and supports AdamW (`CpuAdamW`) only; Muon with
  offload and CPU-offload SFT are rejected.
- SpeCache/MTP speculative greedy decoding is enabled by default for the TUI, `octox
  generate`, and `greedy_generate_with_adapter`; parity tests compare it against cached
  non-speculative decoding for base and LoRA models, tied and untied embeddings, and
  multiple draft lengths.
- Quantized inference and a production serving stack are not implemented.
- Dataset source licenses and provenance must be reviewed before redistributing derived
  datasets or model weights.

## Technical notes

- [Architecture](ARCHITECTURE.md)
- [Dataset preparation](scripts/DATASET_PREPARATION.md)
- [Production baseline](PRODUCTION_BASELINE.md)
- [Production roadmap](PRODUCTION_ROADMAP.md)
- [Changelog](CHANGELOG.md)
- [Release notes](RELEASE_NOTES.md)
