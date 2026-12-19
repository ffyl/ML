# Stage 9 release validation report

## Result

**OctoX v1.0 RELEASE CANDIDATE.** Required inference validation passed. Final `1.0.0`
publication is held because the Rust package and lockfile remain at `0.1.0`; Stage 9
constraints prohibited changing the lockfile.

## Preservation and inventory

- Git is available, but this workspace has no commit/HEAD. Project files are untracked;
  no baseline `git diff` can be produced.
- Before edits, created a complete reflink copy of the workspace at
  `/home/ffyl/ML_stage9_backup_20261220` (54 GB logical size, 28,792 files). XFS reflink
  support was confirmed; representative source, lockfile, dataset, tokenizer, and
  Stage 8B checkpoint SHA-256 values match the original.
- Retained the existing Stage 1–8C source, reports, checkpoints, and experiment
  directories. No prior result was deleted or overwritten.
- Processed Wikipedia data exists at `data/processed/wiki_en/`: 44,105 train documents,
  900 validation documents, 8,192 vocabulary entries. `octox_data verify` passed.

## Checkpoint and inference

- Verified Stage 8B `checkpoint-005000` model, optimizer, metadata, run configuration,
  manifest identity, and tokenizer identity.
- Model SHA-256:
  `6dd81fac8572fe0321f62e0b75665b6c59b8585bfa42066262f88f725d93b18b`.
- Optimizer SHA-256:
  `79a1f306b3ad365ccc3fd3dbff22179f8bf91f88b18688c1695a1e28a029eba9`.
- Greedy CUDA inference passed using the exact dataset tokenizer. The model loader rejects
  non-finite parameters. All 24 generated token IDs were in range and contained no PAD;
  the ByteLevel decoder returned ordinary text. The EOS branch is implemented, but this
  sample stopped at its 24-token limit (`stopped_on_eos=false`), so EOS termination was
  not exercised by the smoke run.
- Output: `target/octox_stage9_inference_smoke.json`. The sample is repetitive and is not
  evidence of reasoning or general language quality.
- Smoke output SHA-256:
  `9bd901e958e4bf670a3401901f5bdd03962a6ca8897ddd5e5307b17ecdb09b70`.
- The validation minimum at step 4800 has no corresponding checkpoint. No reconstruction
  was attempted; the step-5000 checkpoint is the release model.

## Build validation

Passed:

```bash
cargo fmt --all -- --check
CUDARC_CUDA_VERSION=13040 cargo build --release --locked \
  --bin octox_data \
  --bin octox_wiki_pilot \
  --bin octox_wiki_generate \
  --bin octox_wiki_compare
target/release/octox_data verify --input data/processed/wiki_en
CUDARC_CUDA_VERSION=13040 target/release/octox_wiki_generate \
  --checkpoint target/octox_stage8b_5000/checkpoint-005000 \
  --data-dir data/processed/wiki_en \
  --output target/octox_stage9_inference_smoke.json \
  --max-new-tokens 24 \
  --prompt "The history of the Roman Empire"
```

Build used `--locked`; `Cargo.toml`, `Cargo.lock`, dependency versions, CUDA
configuration, vendor patch, architecture, Octonion algebra, and kernels were not changed.
No full test suite, benchmark, or training run was launched. The earlier unrelated
`approx` assertion compilation issue was not retested because the required release build
and inference path passed.

## Files changed for Stage 9

- `README.md`: v1.0 RC overview and build/data/training/inference instructions.
- `ARCHITECTURE.md`: model and Octonion equations.
- `CHANGELOG.md`: Stage history and release-candidate changes.
- `RELEASE_NOTES.md`: environment, artifact inventory, hashes, and known limits.
- `STAGE9_REPORT.md`: this validation report.

The v1.0 package-version/lockfile mismatch is the only identified release gate. After
approval to update package metadata and the lockfile, rerun the locked build before
publishing the final v1.0 tag.
