# Octonion dense GEMM ceiling: stage 1

Large case: batch 1024, `2048 -> 8192`, dense-equivalent operation count
34.36 GFLOP. Measurements use 5 warmups and 25 synchronized samples.

| GEMM path | Median | Dense-equivalent throughput | Relative L2 error vs Octonion FP32 |
| --- | ---: | ---: | ---: |
| cuBLAS SGEMM | 4.149 ms | 8.282 TFLOP/s | `5.262e-7` |
| cuBLAS GEMMEx TF32 | 2.184 ms | 15.733 TFLOP/s | `3.132e-4` |
| cuBLAS GEMMEx FP16, FP32 accumulation | 1.049 ms | 32.760 TFLOP/s | `3.130e-4` |
| cuBLAS GEMMEx BF16, FP32 accumulation | 1.059 ms | 32.453 TFLOP/s | `2.741e-3` |
| Burn FP16 dense GEMM, including expansion and casts | 3.273 ms | 10.499 TFLOP/s | `3.766e-4` |

The standalone Burn dense expansion takes 0.523 ms in the latest run. Adding it
to cuBLAS gives approximate single-layer forward totals of 4.672 ms for SGEMM,
2.707 ms for TF32, 1.572 ms for FP16, and 1.582 ms for BF16. The full Burn FP16
path takes 3.273 ms, about 19.4x faster than the 63.64 ms tiled Octonion forward.
FP16 has relative L2 error close to TF32 and much lower than BF16. These are
forward measurements, not training-step results.

The benchmark uses a full FP32 dense expansion, then host conversion and upload
for the FP16/BF16 inputs. Those conversions/copies are excluded from GEMM timing.
For training integration, generate a dense FP16 weight buffer directly from
compact FP32 master weights and cache/reuse it through forward and dX. Keep the
FP32 compact weights and optimizer state authoritative. Full-step speed, VRAM,
gradient accuracy, and loss agreement remain unmeasured.
