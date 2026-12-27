# Where the H200 spent time between launches

At fixed S=8, moving from B=4 to B=8 halved the launch count per token and increased [unprofiled throughput](README.md) by 9.1%. Both GPU gaps and time spent executing work fell. The traces support investigating launch overhead at B=2 and device kernels at B=8. The repeated B=8, S=16 timing winner was outside this profiling comparison.

## Device timeline

Each Nsight Systems capture covers two 65,536-token updates after five warmups. The [B=2 SKA capture](../h200-1p5b/nsight-analysis.md) came from the earlier session. The [analyzer](../../../scripts/analyze_h200_launches.py) merges kernels, copies and memsets across streams. Busy time is the union of those intervals divided by the span from the first device event to the last.

| Model | B | Kernels | Launches/token | Median / p95 kernel µs | Busy | Gap ms/update | Before API entry ms/update | Correlation coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SKA, earlier | 2 | 499,046 | 3.807 | 5.41 / 60.13 | 67.85% | 2,053.24 | 1,079.39 | 96.00% |
| SKA | 4 | 249,846 | 1.906 | 8.00 / 113.95 | 94.48% | 232.41 | 34.56 | 95.01% |
| SKA | 8 | 125,254 | 0.956 | 13.38 / 211.17 | 97.13% | 110.84 | 6.84 | 94.97% |
| Mamba-2 | 2 | 326,864 | 2.494 | 6.98 / 62.88 | 81.73% | 832.29 | 363.23 | 95.07% |

Coverage is the fraction of gaps ending in a kernel with a unique launch API correlation. The pre-entry column measures the portion of those gaps before the host entered the launch API. It accounts for 52.6% of total SKA gap time at B=2, 14.9% at B=4 and 6.2% at B=8.

The longest B=2 SKA gap lasted 3.679 ms between vectorized elementwise kernels, with 3.665 ms before API entry. The longest B=4 gap (2.877 ms) ended with a memset, outside kernel correlation. At B=8 the largest gap lasted 0.078 ms before a CUTLASS matrix multiply.

**Capture overhead matters.** The profiled device span per update was 6.387 s at B=2 versus 5.0146 s unprofiled. At B=4 and B=8 those pairs were 4.211 versus 4.1659 s and 3.858 versus 3.8201 s. The B=4 to B=8 traces show 122 ms less gap time and 231 ms less busy time per update. Matrix shapes, kernel efficiency, dependencies and profiling overhead all affect the comparison. The traces cannot isolate a launch-only speedup.

## Host calls and safeguards

Launch counts and summed API times cover both updates. Wait counts and durations are per update. Host durations may overlap each other and GPU execution.

| Model | B | Runtime calls / ms | Driver calls / ms | Event waits | Host wait ms | Wait overlapping GPU gaps ms |
|---|---:|---:|---:|---:|---:|---:|
| SKA, earlier | 2 | 446,534 / 2,178 | 52,512 / 327 | 320 | 3.87 | 0.15 |
| SKA | 4 | 223,590 / 1,932 | 26,256 / 304 | 160 | 453.57 | 21.94 |
| SKA | 8 | 112,126 / 2,932 | 13,128 / 521 | 80 | 734.47 | 19.30 |
| Mamba-2 | 2 | 277,232 / 1,397 | 49,632 / 310 | 0 | 0 | 0 |

The counts match two event waits per SKA call for the fallback mask and warm-prefix jitter check. At B=8, only 19.30 ms of 734.47 ms spent waiting on the host coincided with device gaps. Overlap alone cannot establish the cause. Retain both safeguards. Any whole-step CUDA Graph design would need to handle host decisions and variable repair indices.

## Phase attribution

The default NVTX projection attributed less than 0.04 ms per update to backward in each new capture. It missed most autograd worker launches. To estimate the phase spans, correlate kernels with CUDA runtime API records, assign each API start to a CPU NVTX phase window across threads, then measure the first through last kernel for each window. These estimates can include internal gaps and overlap. Fourteen kernels per trace fell outside the phase windows, totaling less than 0.01 ms per update. The historical trace lacked phase annotations.

| Model | B | Forward ms/update | Backward ms/update | Optimizer ms/update | Backward worker kernels across both updates |
|---|---:|---:|---:|---:|---:|
| Mamba-2 | 2 | 1,355 | 3,177 | 22.9 | 244,446 |
| SKA | 4 | 1,386 | 2,804 | 20.2 | 172,094 |
| SKA | 8 | 1,260 | 2,578 | 20.3 | 85,446 |

## Next optimization target

At B=8, the three CUTLASS BF16 matrix multiply variants took 2,256 ms over two updates. The 73,010 vectorized elementwise launches took another 1,156 ms. By comparison, factorization kernels took 32 ms, separate triangular solves took 36 ms and the custom Cholesky kernel took 65 ms. The latter excludes boundary construction and whitening.

Prioritize the backward pass, BF16 matrix multiplies and elementwise fusion at B=8. If smaller microbatches are necessary, measure fixed-shape Mamba and MLP regions separately to test how much launch overhead can be removed.
