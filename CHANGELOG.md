# Changelog

## v1.0 Release Candidate — Stage 9

- Consolidated the architecture, data, build, training, inference, and limitation
  documentation.
- Verified the Stage 8B step-5000 model and optimizer checkpoint, processed Wikipedia
  manifest/tokenizer, and inference-only greedy generation on CUDA.
- Added release artifact checksums and the Stage 9 validation record.
- No changes to Octonion algebra, CUDA kernels, Transformer architecture, dataset,
  tokenizer, dependency versions, Cargo lockfile, CUDA configuration, or vendor patches.
- Package metadata remains `0.1.0`; final `1.0.0` versioning is deferred because it would
  require a Cargo lockfile change outside the approved Stage 9 constraints.

## Earlier development stages

- Stages 1–5: Octonion reference and direct CUDA operations, parity/performance work,
  structured backward/autodiff, and bounded stability experiments.
- Stages 6A–6C: document-preserving Wikipedia/BPE pipeline, Transformer integration, and
  initial CUDA training pilot.
- Stage 7: deterministic checkpoint/resume and validation aggregation checks; greedy
  inference.
- Stage 8A–8B: reproducibility controls and the 5,000-update Wikipedia run.
- Stage 8C: retrospective analysis and three controlled 1,000-update learning-rate runs.

Historical experiment artifacts remain in `target/`; they were not removed.
