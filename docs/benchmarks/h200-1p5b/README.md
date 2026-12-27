# Matched 1.5B SKA benchmark on H200

**The current fused kernels reached 13,145 tokens/s on one H200**, up 1.26% from the pinned fused implementation in the longer comparison. They won all three 50-update pairs. Keep microbatch 2, readout block 64 and Cholesky block 8 for the next distributed comparison.

Eight H200s passed [numerical verification](numerical-parity.md). Timing stopped during the first distributed control, so aggregate throughput is unknown. No real-data pilot or training run was started.

## Single-GPU measurements

Each row summarizes three unprofiled runs. Tokens/s uses 65,536 tokens divided by median seconds per optimizer update. Memory figures are maxima in GiB.

| Implementation | Readout / Cholesky | Timed updates per run | Median s/update | Tokens/s | Peak allocated | Peak reserved |
|---|---|---:|---:|---:|---:|---:|
| Dense | 0 / 0 | 20 | 7.2721 | 9,012 | 54.50 | 56.81 |
| Blocked readout | 64 / 0 | 20 | 5.9525 | 11,010 | 47.82 | 50.91 |
| Pinned fused | 64 / 8 | 20 | 5.0136 | 13,072 | 46.09 | 49.02 |
| Current fused | 64 / 8 | 20 | 5.0146 | 13,069 | 45.94 | 48.88 |
| Pinned fused | 64 / 8 | 50 | 5.0486 | 12,981 | 46.09 | 49.02 |
| Current fused | 64 / 8 | 50 | 4.9856 | 13,145 | 45.94 | 48.88 |

At 20 updates the current fused implementation was 45.0% faster than dense. The difference between the two fused versions was within run-to-run variation. The longer runs separated them. The pinned version took 5.0273–5.0576 s/update and the current version took 4.9772–5.0095. The current version left about 90.9 GiB above peak PyTorch reservation on a 139.8 GiB device.

[All 18 measurements](benchmark-results.csv) include warmup peaks and fallback counters. The log names identify individual trials. Both `b2-s8` and `longer` use `old` for pinned and `new` for current, with the final digit identifying the pair. B is microbatch size, R is the readout block size and S is the Cholesky block size. Blank fallback fields indicate a disabled fused path. All fused runs recorded zero fallback.

## Reproduction

1. Check out `2510c43f5e12d80c437e126a8a82a1edeb27dbd2`. Use the [recorded environment](environment.txt) and sections 1–2B of [AGENTS.md](../../../AGENTS.md). The reference substitutes the three hash-checked kernel files from `bd2f263824b7508e74242e7d31fa7e2fd2ccecb6` in the current harness.
2. Use the [matched model](../../../configs/runs/peer/ska-1p5b-matched.yaml) with 1,501,551,805 parameters. The deterministic probe uses BF16 compute, FP32 SKA, rank 32, K=1, ridge 0.008 and seed 42. Each update processes 32 synthetic sequences of length 2,048 in 16 microsteps. Include backward, clipping and fused AdamW. The probe uses a fixed learning rate of 1e-5 and excludes data loading, checkpointing, evaluation and scheduling.
3. After five warmups per trial, run the 20-update controls and pairs. Repeat with `STEPS=50 pair_one longer "$V1" "$CURRENT" 2 8`. Both sets use pinned first in pairs 1 and 3 and current first in pair 2. Repeat the dense and readout controls twice more with unique labels.
4. Use section 2C for [Nsight Systems profiling](nsight-analysis.md). Exclude profiles from timing medians. For eight-rank verification, follow section 3 on one node. The pending throughput comparison uses 256 sequences per update, 524,288 tokens and the slowest rank's elapsed time.

The benchmark preserves the previous fused shape. Alternative microbatches and block sizes remain fresh-run experiments.
