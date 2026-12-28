# Matched 1.5B SKA on one H200 · Memory and throughput

**The combined experiment saved 16.43 GiB of peak allocation and improved median throughput by 2.64%.** It won all three paired trials at microbatch 8, readout block 64 and Cholesky block 8. The tested changes are local experimental patches against `dd22052a8d9c3db276de0edc547533baa8e2673a`. This report includes measurements only. The branch still runs the original implementation.

| Metric | Paired control | Combined patch |
|---|---:|---:|
| Median tokens/s | 17,155 | 17,608 |
| Median seconds/update | 3.8202 | 3.7219 |
| Peak allocated GiB | 106.79 | 90.36 |
| Peak reserved GiB | 118.24 | 93.70 |
| Device capacity above peak reservation, GiB | 21.56 | 46.10 |

The 24.54 GiB reduction in PyTorch reservation includes allocator effects. The remaining capacity on this 139.8 GiB H200 is an estimate of headroom. We held the microbatch at 8 throughout, so the maximum feasible batch and distributed memory requirements remain unknown.

## Isolated experiments

Each change had its own control trials. We ran the control first in pairs 1 and 3 and the patch first in pair 2. For each experiment, the slowest patched run finished faster than the fastest control.

| Experiment | Control tokens/s | Patched tokens/s | Gain | Patched allocated / reserved GiB | Wins |
|---|---:|---:|---:|---:|---:|
| Loss buffer | 17,135 | 17,339 | 1.19% | 98.96 / 102.58 | 3/3 |
| RMSNorm fusion | 17,163 | 17,426 | 1.53% | 98.19 / 109.35 | 3/3 |
| Both | 17,155 | 17,608 | 2.64% | 90.36 / 93.70 | 3/3 |

- **Loss buffer.** After BF16 log-softmax, only the target column is needed in FP32 for each token's loss. Gathering it and scattering its gradient back into the BF16 layout avoided a dense FP32 buffer across 128,256 vocabulary entries. The weighted reduction and ignored-token mask stayed intact.
- **RMSNorm.** Triton fused the final two FP32 multiplies and their gradient products. PyTorch retained the reductions and the two separate gradient paths into the residual stream. An earlier variant combined those paths too early and failed the accumulated embedding-gradient comparison. It was excluded from timing.

## Confirmation at microbatch 8

The [previous sweep](../h200-1p5b-sweep/README.md) left the Cholesky block choice open and measured the Mamba-2 control at a smaller microbatch. Here all three unmodified configurations ran three times each, rotating which ran first.

| Configuration | Parameters | Median seconds/update | Median tokens/s | Peak reserved GiB |
|---|---:|---:|---:|---:|
| Mamba-2 + SwiGLU | 1,452,562,925 | 3.2903 | 19,918 | 109.18 |
| SKA, block 8 | 1,501,551,805 | 3.8158 | 17,175 | 118.24 |
| SKA, block 16 | 1,501,551,805 | 3.7996 | 17,248 | 118.22 |

Block 16 won three times but gained only 0.43% and saved 0.02 GiB of reservation. We used block 8 under the [section 2A selection rule](../../../AGENTS.md). Before changes, adding ten SKA branches increased time per update by 15.97% at block 8. Both patches touch code shared with the backbone, so an updated architectural comparison would need the same patches on Mamba-2.

## Validation and profiling

All nine focused tests passed on the combined patch. Each accepted variant matched the control on 7,091 records over two complete optimizer updates. Checks included tensor bits, shapes, dtypes, finiteness, per-microstep losses, accumulated gradients before clipping, gradient norms, updated parameters, AdamW moments and fallback counts. Longer training trajectories remain unverified.

Every timed SKA trial recorded zero fallback across 2,000 layer calls and either 31,744,000 blocks at size 8 or 15,872,000 blocks at size 16. All trials fit.

In two-update Nsight captures, the [earlier block-8 trace](../h200-1p5b-sweep/launch-analysis.md) and the combined trace both showed about 111 ms of GPU gaps per update and 97% device busy time. Forward and backward spans fell from 1,260 and 2,578 ms to 1,202 and 2,530 ms respectively. These cross-session spans include autograd worker launches and can overlap. A separate annotated control update attributed about 1,127 ms of matrix multiplication to Mamba's 1,440 × 6,061 input projection, the largest measured kernel group.

## Data and scope

[All 27 unprofiled trials](trials.csv) include the nine confirmation runs and 18 paired measurements. In the CSV, `confirm-s0` denotes Mamba-2, `norm3` is the accepted RMSNorm variant, and `old` and `new` identify each control and patch. The last digit identifies the trial or pair. Empty fallback fields indicate the Mamba-only control.

We used the [same environment](../h200-1p5b/environment.txt) and [matched model](../../../configs/runs/peer/ska-1p5b-matched.yaml) with seed 42, deterministic mode, BF16 compute and FP32 SKA. Each fresh process ran five warmups and 50 timed synthetic updates. Four microsteps of eight sequences at length 2,048 gave 65,536 tokens per update. Timing included backward, clipping and fused AdamW. Profiles were excluded from the medians.

**Recommendation.** Review the combined patch and repeat parity and timing on a clean implementation commit before distributed validation. No eight-GPU timing or real-data training was performed in this experiment.
