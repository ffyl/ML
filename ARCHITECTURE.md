# OctoX architecture and mathematical notes

## Octonion convention

The project uses the Cayley–Dickson product

```text
(a,b)(c,d) = (ac - conjugate(d)b, da + b conjugate(c))
```

with the reference implementation in `src/octonion.rs` and the matching Python reference
in `reference/python/lm_octonion.py`. For basis elements `e_a`, `e_b`, the structure
coefficient `C[a,b,c]` is in `{−1, 0, +1}` and each pair `(a,b)` has exactly one nonzero
output component.

For a compact mathematical label, the equivalent matrix can be written as
`W = [w_ij]`. Here `W` denotes the dense-equivalent linear operator, not the raw
trainable storage. The trainable weight tensor is laid out as
`[8, out_groups, in_groups]`. Each pair of input/output groups has one 8-component
octonion weight rather than a free 8×8 block.
For input `x[n,i,b]` and weights `w[a,j,i]`, the output is

```text
y[n,j,c] = Σ_i Σ_a Σ_b C[a,b,c] w[a,j,i] x[n,i,b]
```

Equivalently, a conventional dense layer is `y = W x`, while this layer applies the
structured block operator represented by the Cayley–Dickson coefficients. With feature
dimensions divisible by eight:

```text
dense parameters     = D_in × D_out
Octonion parameters  = 8 × (D_in / 8) × (D_out / 8)
                     = D_in × D_out / 8
```

This count describes parameterization only. The dense equivalent is not materialized in
the direct CUDA forward, but the parameter ratio does not imply an 8× speedup.

## CUDA and autodiff

`src/layers/octonion_cubecl.rs` contains FP32 CUDA CubeCL forward, `dX`, and `dW`
operations. The forward kernel indexes inputs and weights using Burn-provided strides,
uses the fixed Cayley–Dickson sign masks, and guards output indices at kernel boundaries.
It rejects unsupported dtypes, devices, shapes, and tiled storage layouts. Backward is
registered as a Burn Autodiff operation, which dispatches the custom `dX` and structured
`dW` kernels. The training module therefore uses the structured parameters and does not
construct a dense Octonion weight matrix.

## Transformer

The Stage 8B checkpoint configuration is one decoder-only block:

1. Learned token and positional embeddings (`d_model=128`).
2. Pre-RMSNorm with epsilon `1e-6`.
3. Fused Octonion QKV projection (`128 → 384`), reshaped to four 32-wide heads.
4. Scaled dot-product attention with an autoregressive causal mask.
5. Octonion attention output projection and residual connection.
6. Second pre-RMSNorm, Octonion expansion (`128 → 512`), GELU, Octonion contraction
   (`512 → 128`), and residual connection.
7. Final RMSNorm and an independent, bias-free dense LM head (`128 → 8192`).

The model predicts the next token by shifting logits and targets by one position.
`PAD=0` is excluded from cross-entropy. Validation aggregates the cross-entropy sum over
all valid targets and divides by the total valid-target count; perplexity is the
exponential of this global mean.

## Dataset flow

Each physical source line is a document. Documents remain separate, carry BOS/EOS
boundaries, and are windowed locally with sequence length 128 and stride 127. Training
windows are shuffled by the recorded deterministic SplitMix64/Fisher–Yates sampler;
validation order remains fixed. Token IDs are held in host memory by the data loader and
only the active batch is uploaded to CUDA.

## Inference flow

The inference CLI loads the Burn model record into a plain CUDA model. It does not create
Autodiff or optimizer state. Before generation, it verifies all model parameters are
finite and checks the checkpoint's dataset/tokenizer identity against the manifest.
Greedy decoding suppresses PAD, stops on EOS or the configured generation limit, and
decodes with a runtime ByteLevel decoder without changing the tokenizer artifact.
