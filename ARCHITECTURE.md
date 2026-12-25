# OctoX architecture

## LowRank projections

Every transformer matrix projection is a factorized LowRank layer. The dense weight
matrix is never materialized:

```text
A ∈ R[rank, in_features]
B ∈ R[out_features, rank]
y = (x A^T) B^T
```

The trainable parameter count for one projection is
`rank × (in_features + out_features)`. Initialization uses `Var(A) = 1 / in_features`
and `Var(B) = std_scale² / rank`, so `Var(B A) = std_scale² / in_features`. The default
rank is `min(d_model, 64)`; a run can override it explicitly.

`src/layers/lowrank_module.rs` implements the forward path:

1. Cast input, `A`, and `B` to BF16.
2. Multiply in two GEMMs with FP32 accumulation (`x A^T`, then `(x A^T) B^T`).
3. Cast the result back to the input dtype so surrounding norms, residuals, and losses
   remain FP32 and numerically stable.

Shape, rank, scale, and parameter-shape validation returns typed errors. The module is
used for fused QKV, attention output, and both FFN projections. Embeddings, RMSNorm
parameters, MoE routers, and the LM head remain conventional dense/scalar parameters.

## Tiled causal attention

`src/layers/tiled_attention.rs` implements a FlashAttention-style tiled causal kernel
with online softmax and no materialized `[batch, heads, seq, seq]` score matrix:

- Query and key/value sequences are processed in tiles (`TILED_ATTENTION_BLOCK_SIZE = 64`
  by default; tests cover tile sizes 1, 2, 3, and 64).
- Each query tile maintains running row max, row sum, and output accumulator across key
  tiles.
- Causal masking uses absolute positions: query row `i` represents position
  `query_start + i` and attends to keys `0..=query_start + i`.
- Scores are scaled by `1 / sqrt(head_dim)` using multiplication, and an optional
  additive attention bias is supported.
- `query_start` lets cached incremental decoding reuse the same kernel: cached steps pass
  the current KV-cache length as the query offset.

A unit test compares tiled attention against a dense causal softmax reference for
multiple tile sizes and both `query_start = 0` and a non-zero offset.

## Transformer and checkpoints

`src/models/transformer.rs` builds a decoder-only model:

1. Learned token and positional embeddings.
2. Pre-RMSNorm blocks with fused LowRank QKV, causal tiled attention, LowRank output
   projection, and residual connection.
3. Second pre-RMSNorm, LowRank expansion, GELU, LowRank contraction, and residual.
4. Final RMSNorm and a bias-free dense LM head; weights may be tied to token embeddings.
5. Optional sparse Top-1 MoE from a chosen layer: a router selects one of several
   LowRank FFN experts per token, with an auxiliary load-balancing loss. Expert 0 reuses
   the dense FFN path; additional experts are independent. The fresh LayerNorm weights
   are initialized to zero so a newly enabled MoE branch starts neutral.
6. Optional gradient checkpointing recomputes block activations during backward.

Checkpoint records include model dimensions, vocab/sequence length, tied-embedding and
MoE flags, LowRank rank, `matrix_kernel: "lowrank"`, attention metadata
(`tiled_causal_online_softmax`), and BF16/FP32 GEMM metadata. Inference and resume
validate these fields and reject unsupported matrix kernels. Training uses masked
next-token cross-entropy with PAD excluded; validation aggregates cross-entropy over all
valid targets and reports perplexity as the exponential of the global mean.

## Pretraining optimizers

`src/bin/octox_train/optimizer.rs` builds optimizer groups:

- **AdamW** (default): base optimizer for all groups, with weight-decay exclusions for
  embeddings, norms, and `lm_head` when enabled.
- **Muon** (`--optimizer muon`): Burn's `MuonConfig` with `AdjustLrFn::MatchRmsAdamW`
  updates the LowRank `A`/`B` parameters (selected by parameter-name predicates
  `.lowrank.a` and `.lowrank.b`). Embeddings, norms, routers, and `lm_head` remain on
  AdamW. A focused test verifies a Muon step produces finite loss/gradients/parameters
  and changes parameters.

## CPU offload and residency

`src/lowrank_offload.rs` and `src/lowrank_offload_runtime.rs` implement experimental
LowRank CPU-offload training:

- All FP32 master parameters (LowRank `A`/`B` factors, embeddings, norms, optional
  `lm_head`, MoE routers/experts) live in CPU RAM.
- `LowRankResidencyManager` plus `GpuFactorCache` keep a bounded LRU working set of
  LowRank factors in VRAM. Active factors are pinned while a block's autograd graph
  depends on them; eviction never removes pinned factors.
- A dedicated CUDA transfer stream and pinned double-buffered host memory perform
  asynchronous H2D/D2H transfers and prefetching.
- Training uses a checkpointed two-phase schedule: a no-grad forward pass saves only
  block input activations in CPU RAM; backward recomputes one block at a time with
  autograd, accumulates parameter gradients into CPU memory, and unpins that block's
  factors. `CpuAdamW` updates CPU master weights and invalidates cached GPU copies.
- Optional MoE experts are demand-paged within the same VRAM budget.
- The offloaded runtime uses the same LowRank factors, BF16 GEMM/FP32 accumulation, and
  tiled attention as the standard CUDA model.

Offload requires AdamW (`CpuAdamW`); CLI parsing rejects `--optimizer muon` with
`--lowrank-cpu-offload`, and SFT rejects CPU-offload flags. Checkpoints store CPU master
weights and optimizer state independently of GPU residency metadata.

## SFT and LoRA

`src/sft/` implements supervised fine-tuning of LoRA adapters over a frozen LowRank base:

- `lora.rs`: `LoraConfig` (default rank 8, alpha 16, dropout 0.05, all six targets and
  all layers). Each adapted projection adds `(alpha / rank) * dropout(x) A^T B^T`; `A`
  is random and `B` starts at zero, so the initial adapter delta is exactly zero. Base
  parameters are never updated.
- `dataset.rs`: JSONL records with `instruction`, `output`, optional `input`/`context`;
  Alpaca-style prompt with a response boundary; targets before the boundary are masked
  with `IGNORE_INDEX`; causal shifting is applied before loss.
- `masked_loss.rs`: token-weighted masked cross-entropy over valid response targets.
- `trainer.rs`: optimizer-step batching with micro-batch size 1, gradient accumulation,
  validation on interval/epoch end/final step, deterministic shuffling, resume from
  adapter checkpoints, and checkpoint retention.
- `adapter.rs`: adapter metadata (base identity/hash, tokenizer hash, model config,
  LoRA config, step), save/load validation, numbered checkpoint discovery, and
  `retain_latest_checkpoints`.
- `merge.rs`: folds an adapter into a LowRank base checkpoint without changing the
  LowRank representation. MoE shared-FFN merge is covered by tests.

Adapter checkpoints are written to `OUTPUT/adapters/adapter-NNNNNN`. After each save, the
two latest numbered adapter directories are retained and older numbered checkpoints are
removed. Resume accepts `adapter-NNNNNN` paths and validates compatibility with the base
and tokenizer.

## DPO post-training

`src/sft/dpo.rs` implements DPO on top of the same frozen base and trainable LoRA policy:

- Input JSONL records contain `prompt`, `chosen`, and `rejected`.
- The base model without an adapter is the frozen reference; the LoRA adapter is the
  policy.
- `masked_response_logprob` computes shifted response-token log-probabilities, excluding
  `IGNORE_INDEX` positions.
- Loss is exact DPO:
  `-log sigmoid(beta * ((policy_chosen - policy_rejected) - (ref_chosen - ref_rejected)))`
  evaluated with `log_sigmoid` for numerical stability.
- Because the LoRA `B` factor starts at zero, the first-step policy equals the reference
  and the loss is `ln(2)` (verified by a unit test against the exact softmax formula).
- Checkpoints are written to `OUTPUT/dpo/dpo-NNNNNN`; resume and latest-two retention
  mirror SFT. CLI entry points are `octox dpo ...` and `octox_sft dpo ...`; `octox_sft`
  and `octox_sft merge` handle SFT/merge.

## Inference: KV cache, MTP, and SpeCache

`src/models/inference.rs` implements the inference-time acceleration stack:

- **KV cache**: per-layer key/value tensors stored after forward; `past_len`,
  `truncate`, and `reset` manage absolute positions. Cached single-token steps match
  full-sequence forward within test tolerance.
- **MTP head**: a small multi-token prediction head built from the transformer's hidden
  size and vocabulary, reusing the model's output projection and final RMSNorm. It drafts
  future tokens cheaply.
- **SpeCache**: drafts up to `max_draft_tokens` with the MTP head, verifies the entire
  draft with one cached target forward pass, and accepts the longest matching prefix;
  mismatches fall back to the target model's greedy token. Tests verify identical token
  IDs, text, and EOS behavior against greedy generation for draft lengths 1..=5, both
  with and without a LoRA adapter.

`src/models/generation.rs` loads checkpoints and adapters, validates tokenizer/model
identity and finite parameters, and runs adapter-aware greedy generation. The Model
Studio inference screen searches fine-tuned checkpoints newest-first, supports adapter
step suffixes such as `adapter-000123_resume`, validates that resumed runs use
`lowrank`, and launches generation without Octonion environment variables.

## Dataset flow

Each physical source line is a document. Documents remain separate, carry BOS/EOS
boundaries, and are windowed locally with sequence length `L` and stride `L - 1`.
Training windows are shuffled by the recorded deterministic SplitMix64/Fisher–Yates
sampler; validation order remains fixed. Token IDs stay in host memory by the data
loader and only the active batch is uploaded to CUDA. Dataset artifacts are checksummed
and the tokenizer/vocabulary identity is recorded in the manifest and model run config.
