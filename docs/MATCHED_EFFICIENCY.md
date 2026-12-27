# Matched 1.5B training on H200

Start with the synthetic probe below. The optional training spec
[ska-1p5b-matched-block64.yaml](../configs/runs/peer/ska-1p5b-matched-block64.yaml)
inherits the **full 100B-token, 64-GPU** job and site-specific paths.
Keep the original world size when resuming that job. Use a fresh run for
the comparison and a separate output directory for DDP-only experiments.
Runtime flags do not change the run ID. A nonzero readout block size does.

## Numerical contract

The matched model keeps BF16 training, FP32 SKA, rank 32, width 180 per
head, the learned symmetric gate, ridge 0.008, existing diagonal adjustment,
and K=1. No new parameters or dependencies are required.

[Appendix C.7–C.8](https://arxiv.org/html/2612.00246v1) gives the readout
and its adjoint. We group only the value readout. For a block starting at
token b, let Q hold the rows of X_K, X the gated keys and V the gated values.

    C_before = sum_{i < b} x_i vbar_i^T
    Y_block  = Q C_before + tril(Q X^T, -1) V

Every token sees all earlier writes, including its immediate predecessor.
The inverse factors, G and M still use per-token prefixes. Backpropagation
through the two terms supplies the adjoint of X_K to the existing custom
backward. This avoids a full per-token value matrix and its adjoint.

- model.ska_readout_block_size defaults to 0 for the dense path. Try 64.
- runtime.ddp_no_sync defaults to false. Enabling it reduces gradients
  on the last microbatch of each update. Earlier microbatches accumulate locally.
- runtime.ddp_gradient_as_bucket_view defaults to false. Enabling it allows
  gradients to share storage with DDP buckets.

Blocking and deferred reductions change rounding order. Keep both disabled
for the original reduction order. Compare gradients and a short training
curve on the same examples before committing to a production run.

## Checks

Run from the repository root with the training dependencies installed.

```bash
OMP_NUM_THREADS=1 python -m pytest -q -s -rs \
  code-tests/test_blocked_value_readout.py \
  code-tests/test_ddp_efficiency.py code-tests/test_probe_pdbs.py
```

The FP32 synthetic head test reports unique storage saved for backward
and relative L2 errors for the output and three input gradients. At T=2048,
B=H=1 and seeds 17, 43 and 72 on PyTorch 2.8 CPU, storage fell from 63.156
to 19.609 MiB. Maximum relative errors were 3.42e-7 for the output and
2.53e-5 for the gradients. These measurements exclude other layers, temporary
buffers and optimizer state. The CUDA test checks the full SKA block under
BF16 autocast when a GPU is present.

## One-node comparison

Run in Bash on one eight-GPU node. Each invocation starts fresh with the
same global batch of 256 synthetic sequences at 2,048 tokens each.
The probe reads only the model section of the YAML. Set DDP flags explicitly.

```bash
probe=(torchrun --standalone --nproc_per_node=8 scripts/probe_pdbs.py
  --model-from-run configs/runs/peer/ska-1p5b-matched.yaml
  --seq 2048 --effective-batch 256 --warmup 5 --steps 20 --deterministic)
"${probe[@]}" --pdbs 2
"${probe[@]}" --pdbs 2 --readout-block-size 64
"${probe[@]}" --pdbs 2 --readout-block-size 64 --no-sync
fast=(--readout-block-size 64 --no-sync --gradient-as-bucket-view)
"${probe[@]}" --pdbs 2 "${fast[@]}"
"${probe[@]}" --pdbs 4 "${fast[@]}"
```

At 8 GPUs, microbatches 2 and 4 give 16 and 8 accumulation steps respectively.
Compare the slowest rank's seconds/update, aggregate tokens/s and the highest
per-rank warmup and timed allocator peaks. Use one microbatch size per
distributed invocation so torchrun can stop all ranks on OOM.

The probe times shard loss, backward, clipping, fused AdamW at fixed LR 1e-5
and DDP communication. It reuses batches on device and excludes dataset I/O,
evaluation, scheduling and checkpointing. Repeat with the same global batch
on multiple nodes using the cluster's torchrun rendezvous. Compare tokens/s/GPU
for GPU-hour efficiency and total tokens/s for time to completion.

## Compact incremental Cholesky on eight H200s

Use one shell on a single reserved eight-GPU node in the existing Mamba training
environment. CUDA PyTorch, a matching toolkit with nvcc, Ninja, pytest,
mamba_ssm and causal_conv1d must be available. Keep all eight devices visible.
From the repository root, run

```bash
OUT_DIR="$PWD/chol-$(date +%Y%m%d-%H%M%S)" bash scripts/check_chol_h200.sh all
```

Use `verify` or `bench` in place of `all` to run individual phases. The
script builds for SM90 before timing. Verification requires the previous
fused commit as described below. A failed numerical test stops the combined
command. The single-GPU tests compare CUDA against an independent
FP64 compact recurrence, then check output and all input gradients against
the original dense FP32 path at T=2048. The eight-rank BF16 check compares
the matched SKA residual, residual input gradients and DDP parameter gradients
over two microbatches with the same weights and rank-specific inputs. The
relative L2 thresholds are 3e-4 for FP32 full-head parity and 1e-2 for BF16.
These thresholds apply only to the dense comparison.

The four 1.5B synthetic runs hold the microbatch, initialization, synthetic
examples, sequence length and global batch fixed. The default is 2 sequences
per GPU, 16 microsteps/update, 5 warmup and 20 timed updates. Each case uses
a fresh torchrun. Override PDBS, WARMUP, STEPS or CHOL_BLOCK in the environment.
The summary reports the ratio of seconds per optimizer update. Values above
1 mean faster. The original settings here use the updated probe and runtime
on this branch. The comparison isolates the opt-in features. No shard,
checkpoint, training submission or cluster scheduler is required by the probe.

The default model uses ska_chol_block_size=0. The opt-in comparison
[ska-1p5b-matched-chol8.yaml](../configs/runs/peer/ska-1p5b-matched-chol8.yaml)
requests block size 8, rank 32, FP32 SKA, K=1, readout size 64 and the same
DDP options as the readout comparison. It still describes the full 64-GPU job.

[Appendix C.3](https://arxiv.org/html/2612.00246v1) gives the compact
positive rank-k update. A warp applies it to only the earlier writes in
its block. A second call applies the transposed operator in backward.
PyTorch computes boundary factors, the reverse prefix contractions and the
value readout. The first 64 positions retain dense per-token factorization.
Two conservative heuristics flag a later tile if tr(G^-1) exceeds 32 or
tr(G) tr(G^-1) exceeds 32^3. Failed factorizations are also flagged. The
guard checks only prior keys. Its thresholds are empirical. Review measured
performance before using the training config.

### Bitwise check and paired throughput on eight H200s

The four scheduling and storage changes target the fused path at
[`bd2f263`](https://github.com/anusridh97/Koopman_Mamba/commit/bd2f263824b7508e74242e7d31fa7e2fd2ccecb6).
Run this sequence from the updated checkout on one eight-GPU node. Load
Nsight Systems so `nsys` is on PATH. For a shallow checkout, fetch that
commit or export `CHOL_BASELINE_DIR` pointing at an unpacked copy of it.
The verifier checks the hashes of the three reference kernel files before
loading them. The working tree stays in place.

```bash
export OUT_DIR="$PWD/h200-$(date +%Y%m%d-%H%M%S)"
bash scripts/check_chol_h200.sh verify &&
  bash scripts/check_chol_h200.sh compare &&
  bash scripts/check_chol_h200.sh profile
```

- `verify` compares raw bits, including signed zeros, and rejects nonfinite
  tensors. `bitwise.log` covers FP32 X_K, Y and gradients of X_K, keys,
  queries and gated values at B=2, T=2048, H=8, S=4/8/16, three seeds,
  mixed fallback with a partial tile, jitter retry and a BF16 SKA block.
  `ddp-bitwise.log` checks the matched S=8 block on every rank, including
  local and reduced parameter gradients across two microbatches. Both
  comparisons require identical fallback counts. The separate checks in
  `parity.log` and `ddp.log` still cover agreement with the dense algorithm.
- `compare` times the previous and current fused implementations in separate
  eight-rank launches with the same probe, model, seeds and DDP settings.
  Read `summary.txt` for tokens/s, seconds/update, peak allocated GiB/GPU
  and the ratio of baseline to current seconds/update. Check the fallback
  counts in `baseline.log` and `fused.log`. Use these unprofiled runs for
  throughput. The synthetic probe excludes the input pipeline.
- `profile` records the current fused run after five warmup updates. The
  default capture covers two updates. Set `STEPS` on this command to adjust
  the capture length. The launcher wraps each rank with
  [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
  using `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none
  --capture-range=cudaProfilerApi --capture-range-end=stop`. It writes
  `fused-rank0.nsys-rep` through `fused-rank7.nsys-rep` in `OUT_DIR`.
  Open the NVTX update ranges and compare host event waits, gaps between
  kernels, the two Cholesky launches and exposed NCCL time across ranks.

The guard mask is copied to pinned host memory before the lag products
and compact kernel. A stream event protects the CPU read. The warm and
repair paths also stage the jitter flag and queue the triangular solve
with failed factors replaced by identity. If jitter is needed, the
tentative result is discarded and the original batch retry runs. Either
event can still block the host if it reaches the decision early.

The CUDA block cooperatively stages P and W in two padded 32-by-33 arrays
(8,448 bytes of shared memory). Training retains only the active FP32 q
columns and inverse diagonals for the adjoint. At S=8 this adds 35 rows
of 32 floats per tile, or 16.95 MiB per layer at the default microbatch.
No cache is allocated under `no_grad`. The readout flattens each operand's
batch dimensions once and keeps the original matrix layouts and scan order.
Measure both peak allocation and throughput when choosing a microbatch.

### Fallback work and counters

The layer copies one boolean per candidate block to the host, reusing that
mask for routing and counters. On a hit, the dense solve covers the 64 warm
tokens per head and only the real query positions in flagged blocks. The
repair scans earlier key writes in token order up to each affected head's
last requested position. This preserves the lag across block boundaries
and gradients to earlier keys. An isolated late hit can still require a
long history scan. Clean heads stop after the warm prefix.

At B=2, T=2048, H=8 and block size 8, there are 3,968 eligible head-blocks.
Five full flagged blocks add 40 queries to the 1,024 warm solves. Before
selective repair, even one hit triggered 32,768 dense per-token solves.
These counts exclude the block-boundary factors used on both paths.

Look for `[ska-chol]` in the training log and the benchmark's `fused.log`.
Rank zero reports totals summed across ranks for each logging window and the
last partial window at normal completion. Resume starts a new counter window.
The probe reports only timed forwards. Evaluation, checkpoint recomputation,
warmup iterations and the mandatory 64-token prefix are excluded.

| W&B metric | Meaning |
| --- | --- |
| `ska/chol_fallback_rate` | Flagged blocks divided by eligible blocks across samples, heads and time |
| `ska/chol_call_rate` | Fraction of eligible layer forwards with at least one flagged block, counted per rank |
| `ska/chol_fallback_blocks`, `ska/chol_total_blocks` | Raw numerator and denominator for the block rate |
| `ska/chol_fallback_calls`, `ska/chol_total_calls` | Raw numerator and denominator for the call rate |

The rates are fractions in W&B and percentages on stdout. A final partial
time block counts once. Sequences of at most 64 tokens have no eligible blocks.
