# Tensor Core forward: stage 0 profile

## Workload

RTX 4060 (CC 8.9), Octonion forward, large case `batch=1024, 2048 -> 8192`.
The comparison bench used five warmups and 25 synchronized samples. The Nsys
report contains 31 launches per forward kernel: one correctness readback plus
the warmups and timed samples.

## Synchronized benchmark

| Path | Median | Dense-equivalent throughput |
| --- | ---: | ---: |
| FP32 baseline | 82.84 ms | 414.8 GFLOP/s |
| FP32 tiled | 63.64 ms | 539.9 GFLOP/s |
| Tensor Core prototype | 440.96 ms | 77.9 GFLOP/s |

The Tensor Core prototype is 6.93x slower than tiled. Its max CPU-reference
absolute error is `2.76e-4`.

## Nsight Systems

For the large workload, Nsys reports 31 launches of each forward path:

| Kernel | Total GPU time | Mean per launch | Share |
| --- | ---: | ---: | ---: |
| Tensor Core prototype | 14.092 s | 454.6 ms | 73% |
| FP32 baseline | 2.839 s | 91.6 ms | 14% |
| FP32 tiled | 2.243 s | 72.3 ms | 11% |

`cuLaunchKernel` totals 2.58 ms across 93 launches (27.7 us average). The
19.18 s attributed to `cuEventSynchronize` is host wait time for GPU work, not
additional device compute. The report shows four `cuMemAlloc_v2` calls and
three HtoD / three DtoH async copies over the whole benchmark process; it does
not show per-kernel allocation or copy overhead large enough to explain the
Tensor Core slowdown.

For `batch=1, 64 -> 64`, Nsys reports 31 Tensor Core launches at 1.64 ms mean,
versus 22.7 us baseline and 19.9 us tiled. The synchronized benchmark reports
190 us for the Tensor Core path. Nsys perturbs this small case substantially,
so use it to inspect call structure, not absolute latency. Both measurements
show a large fixed-cost penalty on the small shape.

## Nsight Compute: large Tensor Core launch

Imported from `target/octox_tc_large_ncu.ncu-repz`:

- NCU measured 499.31 ms for its profiled launch; this is about 10% above the
  Nsys mean, so use NCU for hardware counters and Nsys / the synchronized bench
  for comparative wall time.
- Grid `(512, 64, 1)`, block `(32, 1, 1)`: one warp per block, 32,768 blocks.
- 37 registers/thread; 3.07 KiB shared memory/block; no spill metric was
  collected in the lightweight profile.
- Achieved occupancy 49.73%, about 23.87 active warps/SM. NCU reports 56.89
  waves/SM and recommends at least 128 threads/block to improve latency hiding.
- Tensor pipe active: **0.11%** of peak sustained elapsed cycles.
- L1/TEX throughput: 73.17%; LSU instruction throughput: 73.10%; DRAM: 1.08%;
  L2: 10.54%.

## Diagnosis

The current path does not make meaningful use of Tensor Cores: the tensor pipe
is active for only 0.11% of peak cycles while L1/LSU activity is about 73% and
DRAM activity is 1.08%. The launch uses only one warp per block, and the kernel
stages converted FP16 tiles and executes a serial loop over K tiles. The
dominant cost is therefore the current staging/index/load-store and launch
structure around each small MMA tile, rather than external-memory bandwidth or
Tensor Core arithmetic. This is consistent with the 6.93x slowdown.

Do not use this prototype in training. A useful next experiment must increase
work per cooperative block and reuse staged input/weight tiles while reducing
scalar shared-memory traffic. Before that optimization, the stage-1 cuBLAS
reference should establish the GPU's practical GEMM ceiling and precision
tradeoffs.

## Limits of this report

The lightweight NCU report includes register count, occupancy and throughput
counters, but not local-memory spill counters or detailed warp-stall reasons.
It also does not provide a before/after profile of an optimized kernel. The
current measurement is enough to identify negligible Tensor Core utilization
as the main issue, but not to claim that spilling is absent.
