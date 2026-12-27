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
