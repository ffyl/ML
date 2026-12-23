# Mixed Hugging Face corpus for OctoX

The builder creates a **pretraining corpus**, not an instruction-tuning/SFT dataset.
Dialogue records are serialized as ordinary text and trained with the existing causal
next-token objective. This teaches style and turn continuation, but does not by itself
guarantee reliable instruction following or safe shell-command execution.

## Initial mixture

Default target proportions (document counts; actual proportions are printed after filtering):

| Slice | Target | Source |
|---|---:|---|
| English educational/general knowledge | 42% | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) |
| Linux shell / system administration | 18% | `NickIBrody/linux-shell-corpus-ru-en`, `mecha-org/linux-command-dataset`, AskUbuntu questions |
| English conversations | 18% | `OpenAssistant/oasst1` |
| Russian conversations | 14% | `OpenAssistant/oasst1` |
| Other languages | 8% | `OpenAssistant/oasst1` |

These are starting weights, not a claim that the source corpora have equal quality.
FineWeb-Edu is ODC-By 1.0 and subject to Common Crawl terms; OpenAssistant OASST1 is
Apache-2.0; the Linux shell corpus is CC-BY-4.0; the Linux command dataset is Apache-2.0.
Review each source card and attribution requirements before redistributing a resulting
corpus or model. The AskUbuntu source card should be checked for its underlying data
terms. The optional synthetic Russian supplement is CC-BY-4.0.

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r scripts/requirements-dataset.txt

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
