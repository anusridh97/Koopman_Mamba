# Matched 1.5B SKA on one H200 · Microbatch sweep

**Microbatch 8 is the strongest candidate for a fresh run.** At readout block 64 and Cholesky block 16, three trials delivered 17,198, 17,208 and 17,201 tokens/s. The median of **17,201 tokens/s** is 31.6% above the [earlier B=2, S=8 control](../h200-1p5b/README.md) at the same 20-update timing length. This comparison spans two sessions. Within this sweep, all three B=8 configurations beat every B=4 measurement.

The choice between Cholesky blocks 8 and 16 remains open. At B=8 the median for S=16 was just 0.26% ahead of a single S=8 trial. Compare both against B=2, S=8 in alternating order in one session before choosing a distributed candidate. Keep B=2, R=64, S=8 for strict numerical continuity.

## Unprofiled throughput

B is the microbatch size, R is the readout block size and S is the Cholesky block size. All SKA rows use R=64. Each trial had five warmups and 20 timed optimizer updates. The table gives medians for repeated trials and individual measurements otherwise. The [13 new trials](timings.csv) include warmup memory and exact fallback counters.

| Model | B | S | Microsteps | Trials | s/update | Tokens/s | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SKA | 2 | 4 | 16 | 1 | 5.0172 | 13,062 | 46.12 | 49.47 |
| SKA, earlier session | 2 | 8 | 16 | 3 | 5.0146 | 13,069 | 45.94 | 48.88 |
| SKA | 2 | 16 | 16 | 1 | 5.0015 | 13,103 | 45.92 | 48.90 |
| SKA | 4 | 4 | 8 | 1 | 4.3033 | 15,229 | 66.55 | 72.75 |
| SKA | 4 | 8 | 8 | 1 | 4.1659 | 15,732 | 66.12 | 72.30 |
| SKA | 4 | 16 | 8 | 1 | 4.1379 | 15,838 | 66.08 | 72.28 |
| SKA | 8 | 4 | 4 | 1 | 3.9401 | 16,633 | 107.65 | 119.25 |
| SKA | 8 | 8 | 4 | 1 | 3.8201 | 17,156 | 106.79 | 118.24 |
| SKA | 8 | 16 | 4 | 3 | 3.8101 | 17,201 | 106.78 | 118.22 |
| Mamba-2 + SwiGLU | 2 | 0 | 16 | 3 | 3.9536 | 16,576 | 42.81 | 47.41 |

**Memory and scaling.** All eight new SKA shapes fit. B=8, S=16 left 21.6 GiB above peak PyTorch reservation on the 139.8 GiB device. That margin has yet to be tested with DDP. B=4, S=16 reserved 45.94 GiB less and is a useful fallback if distributed memory is tight. The [launch analysis](launch-analysis.md) shows that the GPU spent less time between operations at larger microbatches.

**Backbone control.** Removing ten parallel SKA branches left a 43-layer Mamba-2 + SwiGLU model with width 1,440 and vocabulary 128,256. It has 1,452,562,925 parameters compared with 1,501,551,805 for SKA. At B=2 it delivered 26.8% more tokens/s than the earlier SKA control. Comparing it with B=8 SKA confounds architecture and microbatch size. A B=8 Mamba-2 control would make that comparison more informative. This experiment did not measure Mamba-3.

**Numerical checks.** All 32 new comparisons passed against the pinned fused implementation at the same shape. The checks covered 18 FP32 seed cases, six mixed fallback cases and eight BF16 SKA block cases, including gradients and routing. Changing the shape can change rounding. Every unprofiled SKA trial had zero block and layer-call fallback. Each B=8, S=16 trial covered 6,348,800 blocks and 800 layer calls.

## Scope and reproduction

The measured commit was `fc912171adcd0477d6d8a8c53c70ad84a4bd95e8`. The [environment](../h200-1p5b/environment.txt) matched the earlier session. The [probe](../../../scripts/probe_pdbs.py) used deterministic mode, seed 42, BF16 compute, FP32 SKA and 32 synthetic sequences of 2,048 tokens per update. Timing included backward, gradient clipping and fused AdamW. It excluded data loading, checkpointing and evaluation. There was no distributed timing or real-data training in this sweep.

To reproduce the supplement, follow sections 1, 2, 2A and 2B of [AGENTS.md](../../../AGENTS.md) at the measured commit. The [runner](../../../scripts/bench_one_h200.py) used `--remaining` and passed the `--remaining --check` audit. The [earlier measurements](../h200-1p5b/benchmark-results.csv) include a separate 50-update B=2, S=8 median of 13,145 tokens/s. It was excluded from the 20-update comparison above.
