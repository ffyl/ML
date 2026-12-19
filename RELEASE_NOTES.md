# OctoX v1.0 Release Candidate

## Status

**Release Candidate, not final `1.0.0`.** The primary checkpoint, dataset, tokenizer,
release CLIs, and inference smoke test passed in the documented CUDA environment.
`Cargo.toml` and `Cargo.lock` still identify the Rust package as `0.1.0`. They were not
changed because Stage 9 explicitly preserves the lockfile and dependency state.

## Verified environment

- CachyOS / Arch Linux.
- Rust/Cargo `1.100.1`.
- CUDA Toolkit `13.5.79`; driver `620.85.02`; NVIDIA GeForce RTX 4060.
- Burn `0.22.1`, CubeCL/CubeCL-CUDA `0.11.4`, cudarc `0.19.10`.
- Build uses `CUDARC_CUDA_VERSION=13040` and the existing local `cubecl-llvm` patch.
  cudarc `0.19.10` is not claimed to natively support the installed CUDA 13.5 toolkit.

## Primary model artifact

Directory: `target/octox_stage8b_5000/checkpoint-005000/`

| File | Size | SHA-256 |
|---|---:|---|
| `model.bpk` | 8,555,008 bytes | `6dd81fac8572fe0321f62e0b75665b6c59b8585bfa42066262f88f725d93b18b` |
| `optimizer.bpk` | 17,111,552 bytes | `79a1f306b3ad365ccc3fd3dbff22179f8bf91f88b18688c1695a1e28a029eba9` |
| `checkpoint.json` | — | `85b307a8e07694598eb92d949b6a98ee87b23f9b30ff25b7124fb05f8a20e3bd` |

Parent run metadata:

- `run.json`: SHA-256 `c229d21b709742090f2ee5fc8498b2627f6140d7d4824e6bb44d36d120900de6`
- `summary.json`: SHA-256 `93dc78f7dfe10876c8cf00a5741c1070169ab26390d8ae9960656839c7457692`
- Run ID `octox-1797713328825938725-494326-2026121923`; 5,000 completed updates.
- Final validation loss `5.313877`; best observed `5.308568` at step 4800. No step-4800
  checkpoint exists; the recorded metric must not be presented as a saved model.

## Dataset and tokenizer

Directory: `data/processed/wiki_en/`. All listed hashes were recomputed during Stage 9.

| File | SHA-256 |
|---|---|
| `manifest.json` | `ad3b67506c6fed50d4b06d2a0c5dbefa09dbc1869d54ff65c760ef4228cf15d2` |
| `tokenizer.json` | `a54ccf3999e0416d706ec7f13da0ff839a20da24418c13f5b53d724dc7fe5be6` |
| `train.u32` | `3c69d902337020f557efbaa44b517547e41c04d2a9424b222600310e2487c145` |
| `validation.u32` | `825e862fd86333f85d54e032ff8b6027a2cf96588e93df7a2d1ffc73b6c18205` |

The manifest checksum file contains the manifest hash above. Vocabulary size is 8,192;
the split has 44,105 training documents and 900 validation documents.

## Build and smoke validation

Verified:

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

Inference loaded the checkpoint without Autodiff or optimizer initialization, passed
parameter-finiteness and tokenizer/manifest identity checks, and produced human-readable
text with no PAD or visible ByteLevel `Ġ`. It stopped at the 24-token limit, not EOS.
The output JSON is preserved under `target/octox_stage9_inference_smoke.json`.

## Known limitations

- Generation remains repetitive and limited; no language-quality claim is made.
- Reasoning, programming, mathematics, and Lean 4 have not been evaluated or specially
  trained.
- There is no production persistence or serving system.
- No equal-budget dense Transformer comparison establishes an Octonion speed or quality
  advantage.
- Package version remains `0.1.0`; complete the package/lockfile version change before
  publishing a final `1.0.0` release.
