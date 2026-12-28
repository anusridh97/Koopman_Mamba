# Matched 1.5B training on one H200

**Advance B=8/R=64/S=8 to eight-rank validation.** The clean implementation at `007957d9df73016926d979b1e7bb837452c85638` achieved 17,923 SKA tokens/s. Use four microsteps per rank. B=16 failed in backward. B=4/R=64/S=16 is a contingency requiring its own validation. Communication, rank skew and additional allocations remain unmeasured at this stage.

| Final model | Parameters | Median s/update | Tokens/s, median (range) | Allocated / reserved / sampled device GiB |
|---|---:|---:|---:|---:|
| SKA, ten parallel branches | 1,501,551,805 | 3.6565 | 17,923 (17,917–17,926) | 90.37 / 93.59 / 94.43 |
| Mamba-2 + SwiGLU | 1,452,562,925 | 3.1281 | 20,951 (20,908–20,952) | 81.61 / 85.48 / 86.16 |

Both models used the final shared code, B=8 and 65,536 tokens/update. SKA ran at 85.55% of Mamba-2 throughput and took 16.89% more time per update. The Mamba result is 5.19% above the historical 19,918 tokens/s across sessions. The final SKA median is 4.62% above the initial 17,132 in this session across separate trial sets. The paired effects below are the controlled comparisons.

## What changed

The [implementation diff](https://github.com/anusridh97/Koopman_Mamba/compare/5e5fe36d88f62d3bf393c67d930be2ec67a4e9de...007957d9df73016926d979b1e7bb837452c85638) spans three commits. The starting training code, tests, scripts and configs matched `dd22052`. The [memory study](../h200-1p5b-memory/README.md), [27 historical trials](../h200-1p5b-memory/trials.csv), [earlier sweep](../h200-1p5b-sweep/README.md) and [prior environment](../h200-1p5b/environment.txt) remain unchanged. We reused the S=8 vs S=16 confirmation and the unmodified Mamba control.

- `503450e591e6089a91a8ba8807b41e5bfa6914eb` gathers only targets after BF16 log-softmax, then casts to FP32. Backward scatters BF16 adjoints. The caller still handles weights and ignores.
- `d9d2eb63ac7c4bc7bd4e5c87c8c30c2deda3de5f` fuses the final RMSNorm products while keeping native reductions and the two gradient paths into the residual stream. We excluded the early merged-gradient variant.
- `007957d9df73016926d979b1e7bb837452c85638` writes the logical 6,061-column Mamba input projection with a physical row stride of 6,064. The convolution reuses the xBC slice at forward, recomputation and backward. The weight object, logical GEMM dimensions and contiguous output gradient stay unchanged. The specialization targets the matched B=8 Hopper training path on PyTorch 2.8 with CUDA 12.8.

The first two commits reproduce the recovered model code byte for byte. We extended the tests and checker. Original patch SHA256 values, including the original tests, follow.

| Patch | SHA256 |
|---|---|
| loss | `863492f5f07fb3ac9c5370e50255501fb883b6649831608f07c6a4a6eb45cd73` |
| norm3 | `4e43526743c291a937f6883b85789152c85d503569cfb3d0b1ccd4a4d8e617e3` |
| combined | `37508d62e8ab4bb688de91b90800448620b133a56e67fdaa9f55bddf6a65dd1c` |

## Verification

One NVIDIA H200, driver 580.196.07, Python 3.11, PyTorch 2.8.0+cu128, CUDA toolkit 12.8, Triton 3.4.0, mamba-ssm 2.3.2.post1, causal-conv1d 1.7.0, transformers 4.57.6. Package freeze matched the memory study. The synthetic training probe used seed 42, deterministic settings, 43 layers, width 1440, SwiGLU, BF16 backbone, FP32 SKA, T=2048, 32 sequences per update, clipping at 1 and fused AdamW. No distributed or real-data measurements enter this table.

Each isolated patch passed 60 tests. The clean combination passed 66 and the final clean implementation passed 70, with no skips. Tests cover forward and gradient bytes, signed zero, extreme values, weighted and ignored labels, zero weights, residual accumulation, noncontiguous cotangents, projection layout and fallback. We made no SKA kernel changes.

For loss alone, norm3 alone, both combined, both forward layout experiments and the final clean commit, [the checker](../../../scripts/check_matched_training.py) matched the untouched same-shape control on all 7,099 SKA and 6,219 Mamba-2 records. It compares initialization, identical batches, raw and scaled losses, accumulated gradients before clipping, norm, updated weights, AdamW states, finiteness, shapes, dtypes, fallback counts and actual routing masks. This covers two full optimizer updates. Longer trajectories and other shapes remain outside that check.

To repeat the comparison, copy the checker outside the checkouts. Use separate extension and Triton caches for each root and the environment in AGENTS.md. Run once with MODEL=ska and once with MODEL=mamba.

```bash
(cd "$BASE_ROOT" && PYTHONPATH="$PWD" python "$LAB/check_matched_training.py" --model "$MODEL" --batch 8 --out "$LAB/base-b8-$MODEL")
(cd "$WINNER" && PYTHONPATH="$PWD" python "$LAB/check_matched_training.py" --model "$MODEL" --batch 8 --out "$LAB/winner-b8-$MODEL" --reference "$LAB/base-b8-$MODEL")
```

## Unprofiled comparisons

Each row represents three fresh processes, five warmups and 50 measured updates per process. Order was left/right, right/left, left/right. Rates are medians of the probe's reported tokens/s. Memory is peak allocated / reserved GiB. [All trials](trials.csv) include warmup peaks, device memory sampled every 200 ms and counter denominators. We checked for competing GPU processes before each trial. Sampling may miss brief peaks.

| Trial labels, left → right | Median s/update | Tokens/s | Right wins | Peak GiB |
|---|---:|---:|---:|---:|
| integrated, prepatch → loss + norm3 | 3.8254 → 3.7131 | 17,132 → 17,650 | 3/3 | 106.79 / 118.24 → 90.36 / 93.70 |
| stride-forward, combined → aligned then copied | 3.7235 → 3.7800 | 17,601 → 17,338 | 0/3 | 90.36 / 93.70 → 90.36 / 93.72 |
| direct-view, combined → aligned view | 3.7185 → 3.6639 | 17,624 → 17,887 | 3/3 | 90.36 / 93.70 → 90.37 / 93.59 |

The combined gain was 3.02% against the contemporaneous control. Compared with the prior local study, the new control was 0.0052 s slower and 23 tokens/s lower. The new combined median was 0.0088 s faster and 42 tokens/s higher. Both memory readings matched the previous study. The direct view added 1.49% in its own pairs, with times of 3.6629–3.6650 versus 3.7155–3.7228 s. Avoid multiplying independent paired gains. Every successful 50-update SKA trial had zero fallback blocks out of 31,744,000 and zero affected calls out of 2,000.

**Rejected experiments**

- B=16/R=64/S=8 ran out of memory during warmup backward on the combined commit. A fresh diagnostic repeated the failure. The 7.83 GiB request exceeded 7.60 GiB free, with peaks of 130.74 GiB allocated and 131.58 GiB reserved. No measured updates, shape promotion or Mamba B=16 comparison.
- Aligning the backward input stride changed 3,910,100 of 8,727,840 weight-gradient elements at seed 42, maximum absolute error 4. Both focused runs failed all three cases (1.71 and 1.27 s of pytest, 3.20 GiB sampled device peak). Rejected before training timing.
- Forward alignment with a contiguous copy passed parity but lost every pair. Passing the view through to Mamba instead removed the extra copy and the three xBC stride repairs.

## Projection measurements

Nsight Systems 2026.3.2 captured two updates after five warmups for each model. We used separate module and autograd annotations on the combined commit. The installed Mamba2 calls a bias-free Linear on FP32 input [8, 2048, 1440] and weight [6061, 1440]. Autocast uses BF16 [16384, 1440] with strides (1440, 1) and transposed [1440, 6061] with strides (1, 1440). Both the original output and incoming gradient have row stride 6061. The following are summed kernel times per update for 172 projections, in ms.

| Work | SKA | Mamba-2 |
|---|---:|---:|
| Forward TN | 395.51 | 395.46 |
| Input gradient NN | 368.22 | 368.86 |
| Weight gradient NT | 364.14 | 365.09 |
| Forward cast and fill | 12.20 | 12.20 |
| Backward cast and fill | 21.82 | 21.84 |

There was no separate bias or activation epilogue at the projection. Nsight Compute 2026.3.1 sampled the three corresponding CUTLASS align1 kernels at the actual shape. Forward, input gradient and weight gradient respectively reached 25.77%, 29.56% and 30.34% SM throughput, 12.41–12.50% achieved occupancy and 3.41–4.58% DRAM throughput. Forward L1/TEX throughput reached 95.55%. These are profiler diagnostics. Selection uses unprofiled trials only.

The combined SKA trace was 97.27% busy with 102.09 ms of exposed gaps per update. Only 7.15 ms elapsed before uniquely correlated host launch calls in those gaps. Mamba was 97.95% busy with 65.75 ms of gaps and 0.87 ms before host launch. Across both SKA updates, 160 event waits overlapped 34.72 ms of gaps. The largest SKA gap was 134 microseconds. Both SKA guards stayed enabled. Launch overhead alone cannot explain the timing differences.

Reprofiling the final commit yielded 123,766 SKA launches (0.9443/token) and 80,704 Mamba launches (0.6157/token) per two updates. Each fell by 1,720 launches. The three projection GEMMs still used the same CUTLASS variants, consistent with savings in surrounding layout work. Final busy fractions were 96.99% and 97.95%, with 111.12 and 64.46 ms of gaps per update. The SKA trace included 80 event waits per update and 18.82 ms of wait/gap overlap. Forward, backward and optimizer GPU spans were approximately 1,190 / 2,485 / 20 ms for SKA and 946 / 2,173 / 19 ms for Mamba. These spans use launch correlation across main and autograd worker threads. Host API durations overlap device activity and are excluded.
