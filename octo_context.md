# OctoX — Project Context

## 1. Project goal

OctoX is an experimental language model architecture based on structured Octonion and XOR transformations.

Primary goal: investigate parameter-efficient neural network layers and their scaling properties, with a long-term research target of architectures in the 10B parameter class.

Current hardware:
- NVIDIA RTX 4060 Desktop, 8GB VRAM
- 32GB RAM
- Linux (CachyOS)
- Rust + Burn 0.22.1 + CubeCL

Do not assume that training a 10B model from scratch is possible on this hardware.

## 2. Original Python reference

The original Python implementation is preserved in:

`reference/python/`

Files:
- `lm_octonion.py`
- `lm_params.py`
- `lm_compare.py`
- `lm_data.py`
- `test_lm_params.py`

These files are the mathematical and experimental reference.

Do not rewrite or modify them unless explicitly requested.

## 3. Octonion mathematics

Each octonion contains 8 real-valued components.

Input and output features are divided into groups of 8.

The structured layer computes:

y[n,j,c] = sum_i sum_a sum_b C[a,b,c] * w[a,j,i] * x[n,i,b]

Where:
- x: input tensor
- w: trainable octonion weights
- C: Cayley-Dickson octonion multiplication structure tensor
- y: output tensor

Weight layout:

[8, out_groups, in_groups]

The dense equivalent matrix is generated using:

W[(j*8+c), (i*8+b)] =
sum_a C[a,b,c] * w[a,j,i]

Each dense 8x8 block uses only 8 trainable parameters.

Parameter counts:

Dense: in_features * out_features

Octonion: 8 * in_groups * out_groups

For dimensions divisible by 8, this gives an 8x reduction in linear-layer weight parameters.

Important: preserve the exact Cayley-Dickson multiplication convention used in lm_octonion.py and src/octonion.rs. Do not substitute a different octonion convention.

## 4. Existing Rust implementation

- src/octonion.rs: Cayley-Dickson algebra and dense reference matrix.
- src/layers/octonion_linear.rs: CPU OctonionLinear reference.
- src/main.rs: CUDA parity test.
- src/lib.rs: module declarations.

Burn version: 0.22.1.

CUDA backend currently initializes successfully.

## 5. Verified results

The current CUDA parity test passed:

Batch: 2
Input features: 16
Output features: 16
Maximum absolute error: 7.1265680612e-5
Tolerance: 1e-4

This test uses a dense matrix generated from octonion weights.

It does NOT yet test a direct Octonion CubeCL kernel.

## 6. Previous Python experiments

Python experiments compared:
- Dense
- LowRank
- Kron
- Hybrid
- Octonion
- OctHybrid
- XORBlock
- RSignBlock

At d_model=512, 8 layers, 8 heads, 10M training tokens:

Dense:
- 59,228,672 parameters
- validation loss: 5.03666

Octonion:
- 29,868,544 parameters
- validation loss: 4.99756

XORBlock:
- 29,868,544 parameters
- validation loss: 4.98195

At 30M training tokens:

Dense:
- 59,228,672 parameters
- validation loss: 4.609100
- perplexity: 100.394

Octonion:
- 29,868,544 parameters
- validation loss: 4.638359
- perplexity: 103.375

Octonion reduced total parameters by approximately 49.6% and non-embedding parameters by approximately 87.5%.

These are experimental PyTorch results, not Burn results.

The original Python OctonionLinear materializes a dense matrix during forward. Therefore these benchmarks do not demonstrate the performance of a fused Octonion kernel.

## 7. Current development priorities

Priority 1:
Implement a direct OctonionLinear GPU kernel using CubeCL.

Priority 2:
Compare direct kernel output against:
- CPU OctonionLinear reference
- Dense Burn CUDA reference

Priority 3:
Implement backward propagation and verify gradients.

Priority 4:
Benchmark:
- latency
- throughput
- VRAM usage
- parameter count

Priority 5:
Integrate OctonionLinear into a trainable language model.

## 8. Strict development rules

- Do not change the octonion multiplication convention.
- Do not silently change tensor layouts.
- Do not modify the Python reference.
- Do not update Burn or CubeCL versions without approval.
- Do not remove the local cubecl-llvm patch without approval.
- Do not replace OctonionLinear with ordinary DenseLinear.
- Do not claim a direct GPU kernel exists until it is actually implemented and tested.
- Preserve existing tests.
- Run cargo check and relevant tests after changes.
- Explain every changed file.

Before implementing a task, inspect the existing code and report the proposed changes.
