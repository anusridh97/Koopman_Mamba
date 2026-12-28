# Matched 1.5B training on eight H200s

**The synthetic validation passed.** Select B=8, readout R=64 and Cholesky S=8 with DDP no_sync during the first three microsteps and gradient bucket views enabled. The optimized SKA model won all three same-shape pairs. Its median aggregate throughput improved by 4.63% and its maximum PyTorch reservation fell by 20.73 GiB per GPU. The next step is the 60-update real-data pilot. Production remains gated on the pilot, checkpoint and allocation checks.

## Final comparison

| Model | Slowest rank s/update | Aggregate tokens/s, median (range) | Per GPU | Peak GiB allocated / reserved / device | Least free GiB |
|---|---:|---:|---:|---:|---:|
| Prepatch SKA | 3.8795 | 135,142 (135,108–135,306) | 16,893 | 112.33 / 123.83 / 125.54 | 14.86 |
| Optimized SKA | 3.7079 | 141,397 (141,358–141,627) | 17,675 | 95.99 / 103.10 / 104.81 | 35.59 |
| Optimized Mamba-2 + SwiGLU | 3.1716 | 165,307 (165,271–165,360) | 20,663 | 87.01 / 94.81 / 96.36 | 44.04 |

SKA has 1,501,551,805 parameters and ten parallel branches. Mamba-2 has 1,452,562,925 parameters and no SKA branches. Both optimized models use the same shared implementation. SKA reached 85.54% of Mamba throughput and required 16.91% more time per update. Using the [single-H200 medians](../h200-1p5b-integration/README.md) of 17,923 and 20,951 tokens/s, eight-GPU scaling efficiency was 98.61% for SKA and 98.63% for Mamba. Each denominator is eight times the single-GPU rate for the same model and per-rank batch.

- The B=8 screen measured 141,332 tokens/s over 20 updates. The nine final trials used fresh processes, five warmups and 50 timed updates. We ran prepatch SKA, optimized SKA and Mamba in that order in rounds 1 and 3 and reversed the order in round 2. We retained the interrupted second Mamba log, excluded it from the results and repeated the trial in a fresh process after checking the environment.
- Each timed SKA trial at B=8 over 50 updates had zero fallback blocks out of 253,952,000 and zero affected calls out of 16,000. All ranks reported finite gradient norms. The largest final within-trial time spread was 0.000273% relative to the fastest rank. DDP synchronizes the ranks, so these timings do not isolate collective wait time.
- The [trial table](trials.csv) includes the screen and controls. The [rank table](ranks.csv) has all eight ranks for the 16 instrumented trials. The first ten wrapper trials only expose job-level maxima. Board memory was sampled every 200 ms and may miss short transients. The minimum sampled free space clears the 10 GiB pilot target on every rank.
- At the synthetic median, 99,999,547,392 tokens would take 8.19 days or 1,572 GPU-hours of uninterrupted compute. This excludes data loading, evaluation, saves and interruptions. There is no measured real-data rate yet. A pilot rate below 113,118 tokens/s triggers the prescribed throughput investigation.

## Verification and method

Verified checkout `531cb413f2c436d50a1fc1f0745071ee39975f12` contains the [implementation](https://github.com/anusridh97/Koopman_Mamba/commit/007957d9df73016926d979b1e7bb837452c85638) plus single-GPU results. Prepatch control `5e5fe36d88f62d3bf393c67d930be2ec67a4e9de` used a separate worktree and caches. The single-node NV18 topology and environment matched the single-GPU study, with eight visible H200s, driver 580.196.07, PyTorch 2.8.0+cu128, CUDA 12.8, Triton 3.4.0 and mamba-ssm 2.3.2.post1.

The synthetic benchmark used 43 layers, width 1440, seed 42, deterministic settings, BF16 training, FP32 SKA, T=2048 and global batch 256 (524,288 tokens/update). B=8 uses four microsteps per rank. Each timed update includes backward, gradient clipping and fused AdamW. The same external probe copy saved local timing, peak memory and fallback counters after timing ended on every rank. Only metric export changed. The external probe SHA256 was `e0c8b83b30ec0fbdd19adc3c7897e26e57bdd88d86a00ee7db152606af14f7d5`.

All 14 bitwise cases and 68 GPU tests passed without skips. The B=2 and B=8 distributed SKA checks matched 20 tensors per rank across two microsteps. At B=2 the worst dense relative L2 errors for residual output, residual input gradient and distributed parameter gradient were 0.000300, 0.001001 and 0.003478, below 0.01.

At B=8 the [full-model checker](../../../scripts/check_matched_training.py) compared two optimizer updates including all four microsteps on eight ranks with both DDP flags. Every per-rank reference and candidate record file matched byte for byte, covering 56,792 SKA and 49,752 Mamba records. These include initialization, rank-specific batches, per-microstep losses, accumulated gradients, clipping norms, parameters, AdamW states, fallback counters and routing masks. This tests the same shape and reduction settings over two updates. Different shapes and long trajectories remain outside that claim.

## B=2 controls

At 20 timed updates the original settings reached 69,091 tokens/s, readout alone 82,148, readout plus both DDP options 86,790 and the current fused path 88,419. These rows used the shared optimizations available at B=2. The projection specialization is B=8 only.

With R=64, S=8 and both DDP options fixed, the current kernels won one of three 20-update pairs against the three pinned files from `bd2f263` (88,135 vs 89,146 median tokens/s). Alternating order over 50 updates gave two wins in three, with medians of 88,867 vs 87,754. The ranges overlapped and the direction changed. We retained the incumbent kernels and consider their isolated effect unresolved. The B=8 prepatch comparison above measures the shared training changes at fixed kernel settings.

B=16 exhausted memory during the single-GPU screen. B=8 provided stable timings and ample device headroom with no reason to retest B=4.
