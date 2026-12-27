# Matched 1.5B SKA profiling on one H200

Section 2C of [AGENTS.md](../../../AGENTS.md), Nsight Systems 2026.3.2, CUDA and NVTX. Each trace captures two synthetic updates after five warmups. B=2, R=64, S=8, T=2048 with 16 microsteps per update. The reference uses the three pinned files at bd2f263 with the same driver as 2510c43.

| Measurement over both updates | Pinned | Current |
|---|---:|---:|
| Cholesky kernel calls | 640 | 640 |
| Cholesky GPU time (ms) | 192.440 | 69.363 |
| Total GPU kernel time (ms) | 8744.769 | 8603.397 |
| Total kernel launches | 500966 | 499046 |
| CUTLASS Kernel2 BF16 matrix multiplies (ms) | 2430.530 | 2430.304 |
| GPU copy time (ms) | 52.363 | 52.243 |
| Host cudaMemcpyAsync API time (ms) | 194.985 | 92.428 |
| Host stream or event synchronization (ms) | 4.249 stream | 7.731 event |
| Gaps between recorded GPU activities (ms) | 3774.207 | 4106.487 |
| Fallback blocks | 0 / 1,269,760 | 0 / 1,269,760 |
| Layer calls with fallback | 0 / 320 | 0 / 320 |

The Cholesky kernel took 64% less GPU time, saving 123 ms across two updates. It accounted for 0.81% of current kernel time. The three CUTLASS Kernel2 variants accounted for 28.25%. Investigate these BF16 matrix multiplies and the cost of issuing nearly half a million kernel launches before further Cholesky tuning.

The current trace had 332 ms more time with no recorded kernel, copy or memset between the first and last device events. This made the profiled window longer. Tracing can perturb launch timing. These gaps alone do not establish a host bottleneck. Host API durations can overlap GPU execution and should not be added to device time. The unprofiled 50-update medians in the [benchmark report](README.md) remain the basis for the 1.26% throughput gain.

## Reproducing the analysis

Run the two single-GPU trace commands in section 2C. Use the `cuda_gpu_kern_sum` and `cuda_api_sum` reports for kernel and API totals. In each SQLite export, group kernel durations by short name for `chol_block` and inspect the demangled names for the three BF16 CUTLASS variants. Compute gaps by subtracting the union of kernel, memcpy and memset intervals from the span of those events.

The raw Nsight captures and SQLite exports remain local. No distributed profiling was performed.
