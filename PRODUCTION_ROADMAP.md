# OctoX: code-focused model roadmap

## Goal and scope

Build a compact coding assistant around OctoX's Octonion Linear layers. The target is
useful code completion, explanation, debugging, and eventually repository-level patch
work. This is the long-term direction for OctoX; it is not a claim that the current model
is near frontier assistants.

Keep the existing Cayley-Dickson convention. Optimize the **total model artifact on disk**
and report quality and runtime memory alongside it. Octonion projections currently save
parameters only in selected Transformer layers; embeddings and the dense LM head remain
large FP32 tensors.

## Current model gaps

- The saved Stage 8B network has 2.14M parameters, one Transformer layer, a context of
  128 tokens, and repetitive generation.
- The training corpus is an English Wikipedia dump, not code. It contains about 40.6M
  train tokens.
- The current data reader treats each physical line as a complete document and collapses
  whitespace. That loses multiline code structure and indentation, so code files cannot
  be fed through the existing wiki preprocessing unchanged.
- Tokenizer markers are PAD/UNK/BOS/EOS only. Code infilling needs FIM prefix/middle/
  suffix markers; assistant tuning also needs a versioned chat template and role markers.
- The model has learned absolute positions capped at 128. Generation recomputes the full
  prefix each step and has no KV cache.
- The 2,048-wide, four-layer pilot (the `d_ff=8192` run) has a 236 MB model file and used
  about 3.9 GiB peak process memory. Its ten-update run is only a hardware/training smoke,
  not evidence of coding ability.

## Stages

### Stage 0 — Freeze target and compute limits

- Set explicit artifact-size, runtime-memory, context-length, language, and task targets.
- Keep the working CUDA terminal as the training environment. The Codex command sandbox
  cannot see the GPU, but the user's terminal can.
- Preserve the Stage 8B model and existing Wiki runs as baselines; do not relabel them as
  code-model results.

### Stage 1 — Build a code-aware data pipeline

- Keep the Hugging Face English Wikipedia dump as optional general-language material.
- Add a separate source-code importer that preserves newlines, indentation, file paths,
  programming language, repository identity, and per-file license/provenance metadata.
- Store records as structured multiline documents, not newline-delimited raw source lines.
- Deduplicate exact and near-duplicate files, split by repository to reduce leakage, and
  reserve an untouched validation/test set.
- Start with a manageable subset; The Stack v2 is tens of terabytes, so it is not a
  sensible first local download. Its records can have varied original licensing terms,
  and provenance must be retained. See [BigCode's dataset and licensing notes](https://www.bigcode-project.org/docs/about/the-stack/)
  and [the Hugging Face dataset card](https://huggingface.co/datasets/bigcode/the-stack-v2).

**Done when:** one small code corpus can be rebuilt/verified and reports languages, tokens,
repository splits, license categories, deduplication, and source hashes.

### Stage 2 — Tokenizer and code objectives

- Train a code-capable tokenizer on the training split only; measure tokenization
  efficiency across the chosen languages before fixing the vocabulary.
- Add FIM markers for infilling and stable chat/role/end-of-turn markers for later SFT.
- Keep tokenizer IDs and chat/FIM template versioned with the model artifact.
- Prepare next-token completion examples and FIM examples without crossing file/repo
  boundaries.

**Done when:** code round-trip/tokenization tests preserve whitespace and delimiters, and
training/validation examples have verified FIM and document boundaries.

### Stage 3 — Choose a model that fits the artifact and hardware budgets

- Make the architecture configurable from a run manifest rather than relying on pilot
  constants. Decide context length and target parameter count from the GPU and disk budget.
- Retain Octonion Linear and compare it with Dense and same-parameter XOR/sign controls
  in the same Rust architecture.
- Evaluate tying token embeddings to the output head, grouped quantization, and INT8
  export. These may shrink the *whole* artifact more than Octonion projections alone.
- Plan inference memory separately: a smaller file does not save VRAM unless inference
  executes the compressed weights directly.

**Done when:** a small candidate runs for a meaningful token budget without divergence,
fits the chosen VRAM limit, and has a measurable artifact-size advantage.

### Stage 4 — Train a code base model

- Mix code with documentation and a smaller amount of general text; code-only next-token
  training does not automatically produce a conversational assistant.
- Tune learning rate and initialization on short controlled runs before long runs. The
  previous 2,048-wide pilot's LR `0.003` degraded loss over ten updates, so it must not be
  carried forward without a fresh sweep.
- `scripts/scale_lr_sweep.sh` now runs a matched 100-update preflight at `0.0001`,
  `0.0003`, and `0.001` with the same seed and sampled validation. This is a stability
  check on Wikipedia material, not code-quality evidence.
- Train by explicit total updates or complete epochs. The current corpus has 341,462
  training windows, or 42,683 updates per epoch at batch size 8.
- Use a small deterministic validation sample for frequent checks and reserve full-split
  validation for explicit measurement points.
- Evaluate loss by language and objective (completion/FIM), save validation-best and
  final checkpoints, and record token budget, seed, throughput, VRAM, and file bytes.
- Decide whether to train from scratch or distill/adapt from a licensed coding teacher.
  A strong assistant from scratch is not realistic with the current 40M-token corpus.

**Done when:** the base model reliably learns held-out code completion/FIM tasks and
controlled comparisons quantify the Octonion quality/storage/runtime tradeoff.

### Stage 5 — Teach chat, debugging, and code editing

- Supervised fine-tune on licensed prompts and answers: explain code, write functions,
  diagnose errors, generate tests, and produce diffs.
- Include multi-turn examples and repository/file context if repository editing is a goal.
- Add preference tuning only after a stable SFT model and held-out evaluation exist.
- Add tool use as a separate protocol/system layer: compiling and running tests are
  external tools, not capabilities supplied by Octonion Linear alone.

**Done when:** the model follows a documented chat template and has held-out evidence for
the intended coding tasks.

### Stage 6 — Evaluate code quality safely

- Build an internal test harness that runs generated code in a restricted environment.
- Use functional tests for small coding tasks and a held-out repository-patch suite.
- HumanEval-style tasks are useful for short function synthesis but do not cover debugging
  or repository work. [EvalPlus/HumanEval+](https://github.com/evalplus/evalplus) expands
  unit tests; [SWE-bench](https://github.com/SWE-bench/SWE-bench) evaluates patches for
  real GitHub issues.
- Pin benchmark versions, filter known overlaps from training, and report pass rates plus
  failures. Do not select the model from training loss alone.

**Done when:** repeatable tests measure completion, infilling, debugging, and patching, with
no benchmark data included in training.

### Stage 7 — Fast, compact release

- Implement quantized loading and incremental decoding/KV cache for the selected context
  length.
- Package model, tokenizer, chat/FIM template, config, license/provenance, and checksums;
  omit optimizer, corpus, and training logs.
- Compare FP32 and quantized outputs and report artifact bytes, runtime memory, latency,
  and benchmark quality.

**Done when:** another user can verify and run the code assistant from the package on the
stated hardware without training files.

## Immediate work order

1. Define the first product task as **code completion + FIM**, before agent-style repo work.
2. Implement the multiline code-data importer and provenance manifest.
3. Add tokenizer markers and a code/FIM validation set.
4. Run small training sweeps and controlled Dense/Octonion/XOR comparisons.
5. Add instruction tuning, coding evaluation, quantization, and KV cache.

## Decisions to record

- Supported languages and whether Rust is the first target language.
- Desired weight-file size, context length, and runtime VRAM ceiling.
- Training from scratch versus licensed teacher distillation.
- Data license policy and whether code with attribution obligations is acceptable.
- Whether OctoX must edit repositories via tools or initially only answer/generate code.
