# OctoX — v1.0 Release Candidate

OctoX is an experimental decoder-only language model that replaces selected dense
Transformer projections with structured Octonion linear layers. The project investigates
parameter reduction under this structural constraint; it does not claim better speed or
language quality than a dense Transformer.

**Release status: Release Candidate.** The Stage 8B checkpoint loads and generates text in
the current CUDA environment. changing that for a final `1.0.0` release requires an
explicit package/lockfile version update, which was intentionally not made in Stage 9.

## Architecture and mathematics

The model uses learned token and position embeddings, pre-RMSNorm Transformer blocks,
causal scaled dot-product attention, GELU feed-forward layers, residual connections, a
final RMSNorm, and an independent bias-free dense language-model head. In the released
Stage 8B configuration the model has one layer, `d_model=128`, four attention heads,
`d_ff=512`, and an 8,192-token vocabulary. QKV, attention output, and FFN projections use
Octonion layers. See [ARCHITECTURE.md](./ARCHITECTURE.md) for layouts and equations.

An Octonion layer stores one 8-component weight for each pair of input/output groups.
For standard dense multiplication:

```text
y = W x
```

For the structured layer:

```text
y[n,j,c] = Σ(i,a,b) C[a,b,c] w[a,j,i] x[n,i,b]
```

The weights have shape `[8, out_groups, in_groups]`; the equivalent dense parameter
counts are `D_in × D_out` versus `D_in × D_out / 8`. This is a parameter constraint, not
a guarantee of an 8× speedup or improved quality. The implementation preserves the
project's Cayley–Dickson convention and computes directly without materializing dense
weights in the CUDA layer.

## Requirements and verified environment

- CachyOS / Arch Linux, Rust `1.100.1`, Cargo `1.100.1`.
- CUDA Toolkit `13.5.79`, NVIDIA driver `620.85.02`, GeForce RTX 4060.
- Burn `0.22.1`, CubeCL and CubeCL-CUDA `0.11.4`, cudarc `0.19.10`.
- The existing local `cubecl-llvm` Cargo patch is required.

The installed CUDA Toolkit is 13.5. cudarc `0.19.10` does not natively recognize that
toolkit in this build configuration; use the existing compatibility override
`CUDARC_CUDA_VERSION=13040`. This selects the CUDA 13.4 bindings and is a build workaround,
not a claim of native cudarc CUDA 13.5 support.

Build the four project CLIs without changing the lockfile:

```bash
CUDARC_CUDA_VERSION=13040 cargo build --release --locked \
  --bin octox_data \
  --bin octox_wiki_pilot \
  --bin octox_wiki_generate \
  --bin octox_wiki_compare
```

This command was verified for Stage 9. Formatting check:

```bash
cargo fmt --all -- --check
```

The project intentionally pins dependencies and keeps:

```toml
[patch.crates-io]
cubecl-llvm = { path = "vendor/cubecl-llvm" }
```

Do not remove the patch or the CUDA override as a release cleanup.

## Wikipedia data and tokenizer

The processed English Wikipedia corpus treats each physical LF-delimited record as a
document. Preprocessing preserves case and wiki markup, replaces the recorded U+009D
control character with a space, groups duplicates within a split, and trains BPE on train
documents only. The split is 44,105 train documents and 900 validation documents, selected
deterministically with seed `20260326`.

The exact `tokenizers` crate version is `0.22.1`; vocabulary size is 8,192 with
`PAD=0`, `UNK=1`, `BOS=2`, `EOS=3`. Token IDs are stored as checksummed little-endian u32
records with document boundaries. Sequence length is 128 and stride is 127; windows do
not cross documents. The manifest, tokenizer, and both split artifacts are checksum
verified by the loader.

Verify the existing processed dataset (verified in Stage 9):

```bash
target/release/octox_data verify --input data/processed/wiki_en
```

This found 44,105 train documents, 900 validation documents, 8,192 vocabulary entries,
40,565,614 train tokens, and 872,315 validation tokens. Do not run `prepare` over the
existing directory unless deliberately creating a separate dataset output.

## Training and resume

Training is an experimental CLI, not a release validation step. The completed main run
used one layer, batch 8, FP32, sequence length 128, Burn AdamW, LR `0.003`, weight decay
`0.1`, seed `2026121923`, and 5,000 updates. Its exact historical configuration and logs
are preserved in `target/octox_stage8b_5000/`.

The existing command shape for a **new, unique run** is:

```bash
CUDARC_CUDA_VERSION=13040 cargo run --release --locked --bin octox_wiki_pilot -- \
  --data-dir data/processed/wiki_en \
  --output-dir target/new_unique_run \
  --updates 5000 \
  --validation-interval 100 \
  --seed 2026121923 \
  --lr 0.003 \
  --weight-decay 0.1
```

Do not launch a long training run as part of release validation. For resume, provide the
checkpoint directory, a new output directory, and the desired total update target; the
sampler cursor and optimizer state are restored from checkpoint metadata:

```bash
CUDARC_CUDA_VERSION=13040 cargo run --release --locked --bin octox_wiki_pilot -- \
  --data-dir data/processed/wiki_en \
  --resume-from CHECKPOINT_DIR \
  --output-dir target/new_resume_run \
  --updates TOTAL_UPDATE_TARGET
```

Checkpoints from before the Stage 7 metadata format are inference-only. Exact continuation
across different CUDA devices, drivers, or CubeCL versions is not guaranteed.

## Inference

Inference uses the Stage 8B step-5000 model with the matching processed tokenizer. The
loader checks dataset/tokenizer identities and rejects non-finite model parameters;
generation runs without Autodiff or optimizer initialization. Greedy decoding masks PAD,
stops on EOS or `max_new_tokens`, and applies the ByteLevel decoder at runtime.

Stage 9 smoke command:

```bash
CUDARC_CUDA_VERSION=13040 target/release/octox_wiki_generate \
  --checkpoint target/octox_stage8b_5000/checkpoint-005000 \
  --data-dir data/processed/wiki_en \
  --output target/octox_stage9_inference_smoke.json \
  --max-new-tokens 24 \
  --prompt "The history of the Roman Empire"
```

It completed successfully. The generated sample was:

> (Marchs) is a mountain in the city of the SS. The village is the village of the village

It contained no PAD token or visible `Ġ`; it stopped at the 24-token limit rather than
EOS. The CLI refuses to overwrite an existing output file, so choose a new `--output`
path for another run.

## Results

- **Stage 8B:** 5,000 successful updates; final validation loss `5.31388`, best observed
  `5.30857` at step 4800. The step-4800 validation measurement exists, but no model
  checkpoint was saved at that step; do not reconstruct or label another checkpoint as it.
- **Stage 8C:** three controlled 1,000-update runs at LR `0.003`, `0.001`, and `0.0005`;
  best final validation loss was `5.92282` at LR `0.003`. These shorter runs are not
  directly comparable as a quality claim against the full 5,000-update run.
- Generated text is currently repetitive and limited. These results do not demonstrate
  reasoning or general language-model quality.

Detailed runs, metrics, and reports are preserved under `target/`; release artifact hashes
and known limitations are in [RELEASE_NOTES.md](./RELEASE_NOTES.md).

## Known limitations

- OctoX is experimental; generation quality is limited and repetitive.
- Reasoning, programming, and mathematical proof capabilities have not been established.
- Lean 4 integration is absent.
- No specialized programming or mathematics training/evaluation was performed.
- Local checkpoint save/resume exists, but a production persistence/serving system does not.
- No equal-budget dense Transformer comparison has established a quality or speed advantage.
- The parameter reduction is structural; it does not prove faster execution or better results.
