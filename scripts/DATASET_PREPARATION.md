# Mixed Hugging Face corpus for OctoX

The builder creates a **pretraining corpus**, not an instruction-tuning/SFT dataset.
Dialogue records are serialized as ordinary text and trained with the existing causal
next-token objective. This teaches style and turn continuation, but does not by itself
guarantee reliable instruction following or safe shell-command execution.

## Initial mixture

Default target proportions (document counts; actual proportions are printed after filtering):

| Slice | Target | Source |
|---|---:|---|
| Rust source code | **25%** | `NickIBrody/rust-code-suite` (per-record permissive-license filter) |
| Rust tasks and explanations | **5%** | `Convence/Rust-Coder` |
| Other programming languages | **15%** | `macrocosm-os/code-parrot-github-code` (Parquet mirror; selected languages and permissive licenses) |
| Linux, shell and administration | **15%** | Linux shell corpus, Linux command dataset, AskUbuntu |
| English education/general knowledge | 15% | `HuggingFaceFW/fineweb-edu` |
| English conversations | 7% | `OpenAssistant/oasst1` |
| Russian conversations | 6% | `OpenAssistant/oasst1` |
| Other languages | 2% | `OpenAssistant/oasst1` |

The configured weights sum to 90 and are normalized by the builder. The resulting target
mixture is therefore approximately **33.3% Rust-specific**, **50% programming overall**,
and **66.7% programming plus Linux**. The remaining 33.3% is general knowledge and
conversation, so the model does not become a code-only autocomplete engine. Actual
proportions can differ when a source cannot supply its quota.

Rust source files are kept only when their per-record license is in this allowlist:
MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Unlicense, CC0-1.0 or Zlib. The original
license/provenance metadata must still be reviewed before redistributing a corpus or model.
The Stack-style GitHub corpora contain code from many repositories and do not have one
universal license. See the [Rust Code Suite card](https://huggingface.co/datasets/NickIBrody/rust-code-suite),
[Rust-Coder card](https://huggingface.co/datasets/Convence/Rust-Coder), and
[Parquet-converted GitHub Code mirror](https://huggingface.co/datasets/macrocosm-os/code-parrot-github-code).

FineWeb-Edu is ODC-By 1.0 and subject to Common Crawl terms; OpenAssistant OASST1 is
Apache-2.0. Linux source licenses vary and must be checked on each dataset card.
The builder records source IDs and license notes in `corpus_sources.json`.

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --upgrade -r scripts/requirements-dataset.txt

# Build the Rust tokenizer and OctoX binary artifacts writer.
CUDARC_CUDA_VERSION=13040 cargo build --release --locked --bin octox_data
```

If your local Cargo.lock has not yet been refreshed after adding the TUI dependencies,
run the first Cargo build without `--locked`, then use `--locked` for subsequent builds.

## First run: small pilot

```bash
python scripts/prepare_dataset.py \
  --max-docs 20000 \
  --min-docs 10000 \
  --output data/octox_mixed_pilot
```

## Larger corpus

```bash
python scripts/prepare_dataset.py \
  --max-docs 100000 \
  --min-docs 50000 \
  --scan-multiplier 500 \
  --output data/octox_mixed_100k
```

To add the synthetic bilingual Russian prompt/response fallback:

```bash
python scripts/prepare_dataset.py --max-docs 100000 \
  --ru-supplement --output data/octox_mixed_100k
```

The Python stage streams from Hugging Face rather than materializing the full source
datasets in RAM. It writes one normalized document per line to `corpus.txt`, records
source counts and declared licenses in `corpus_sources.json`, and calls:

```bash
target/release/octox_data prepare-custom \
  --input data/octox_mixed_100k/corpus.txt \
  --output data/octox_mixed_100k/processed \
  --seq-len 128 --validation-docs 5000 --vocab-size 8192 --seed 20261223
```

The Rust pipeline trains the ByteLevel BPE tokenizer on the training split only, adds
OctoX BOS/EOS tokens, keeps document boundaries, writes checksummed `train.u32` and
`validation.u32` files, and creates the manifest expected by the Rust trainer.

Verify the result:

```bash
target/release/octox_data verify --input data/octox_mixed_100k/processed
```

Then select `data/octox_mixed_100k/processed` as the dataset directory in OctoX Model
Studio, or pass it to the training CLI as `--data-dir`.

## Important limitations

- The Linux slice is command/help/Q&A/dialogue material, not a complete mirror of kernel
  documentation or man pages.
- The script applies basic length, whitespace, printability and exact-text deduplication
  filters. It is not a semantic quality or safety classifier.
- The requested mixture is approximate. If a source cannot supply its quota, the script
  reports actual counts; it does not silently pretend the target ratio was achieved.
- For a model expected to execute shell commands, add a separate evaluation suite and
  strict command-safety policy. Training on command examples is not a safety guarantee.
- This corpus is for continued pretraining from scratch/current initialization. A later
  dedicated SFT stage should use structured prompt/response examples and a loss mask that
  trains on assistant turns, rather than treating every source as plain text.
