#!/usr/bin/env python
r"""Measure training memory and throughput on a resolved model_config.json.

    python scripts/probe_pdbs.py --model_config model_config.json --pdbs 1,2,4
    torchrun --standalone --nproc_per_node=8 scripts/probe_pdbs.py \
        --model_config model_config.json --pdbs 4 --effective-batch 256 \
        --no-sync --gradient-as-bucket-view --deterministic

One distributed size per torchrun. A worker that encounters OOM exits with
an error so torchrun can terminate its peers. Use a fresh invocation to retry.

The benchmark reuses synthetic batches already on the device. Timed steps
include the shard loss, backward, clipping, AdamW and any DDP communication.
They exclude data loading, checkpointing, evaluation and LR scheduling.
"""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist

# experimentation/ is available only from the checkout, not the installed wheel.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experimentation.run.train_argv import ddp_grad_accum
from experimentation.training.amp import amp_for
from experimentation.training.optim import param_groups
from experimentation.training.task import ShardTask
from koopman_lm.kernels.chol_stats import CholStats


def _parse_args(argv, world):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--model_config", help="model JSON/YAML or registry name")
    source.add_argument("--model-from-run", help="read just the model from a run YAML, following extends")
    ap.add_argument("--pdbs", default="1,2,4", help="comma-separated per-GPU microbatches")
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=6, help="timed optimizer steps")
    ap.add_argument("--warmup", type=int, default=2, help="untimed optimizer steps")
    ap.add_argument("--nsys", action="store_true",
                    help="capture only timed updates with Nsight Systems --capture-range=cudaProfilerApi")
    ap.add_argument("--effective-batch", type=int, help="global sequences per update (default: one microstep)")
    ap.add_argument("--no-sync", action="store_true", help="sync DDP only on the final microstep")
    ap.add_argument("--gradient-as-bucket-view", action="store_true")
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--readout-block-size", type=int, help="override SKA readout block size (0 disables)")
    ap.add_argument("--chol-block-size", type=int, choices=(0, 4, 8, 16),
                    help="override fused CUDA Cholesky block size (0 disables)")
    args = ap.parse_args(argv)
    try:
        sizes = [int(s) for s in args.pdbs.split(",")]
    except ValueError:
        ap.error("--pdbs requires comma-separated integers")
    if min(world, args.seq, args.steps, args.warmup, *sizes) < 1:
        ap.error("world size, sequence length, steps, warmup and microbatches must be positive")
    if world > 1 and len(sizes) != 1:
        ap.error("use one --pdbs size per torchrun so an OOM cannot strand other ranks")
    if args.nsys and len(sizes) != 1:
        ap.error("use one --pdbs size per Nsight Systems capture")
    if world == 1 and (args.no_sync or args.gradient_as_bucket_view):
        ap.error("DDP options require a distributed run")
    if args.readout_block_size is not None and args.readout_block_size < 0:
        ap.error("--readout-block-size must be nonnegative")
    if args.effective_batch is not None and args.effective_batch < 1:
        ap.error("--effective-batch must be positive")
    try:
        args.plans = [(b, ddp_grad_accum(args.effective_batch or b * world, b, world))
                      for b in sizes]
    except ValueError as exc:
        ap.error(str(exc))
    return args


def _shard_batches(pdbs, accum, seq, vocab, rank, world, device):
    """Match the shard's one-token offset and all-ones fallback loss weights."""
    # Same global examples for each fixed-batch comparison. Stride by global
    # rank as in DistributedSampler, then upload only this rank's portion.
    rows = torch.randint(vocab, (pdbs * accum * world, seq + 1),
                         generator=torch.Generator().manual_seed(42))[rank::world]
    x = rows[:, :-1].contiguous().to(device)
    y = rows[:, 1:].contiguous().to(device)
    weights = torch.ones((pdbs, seq), dtype=torch.float32, device=device)
    return [dict(input_ids=ids, labels=labels, loss_weights=weights)
            for ids, labels in zip(x.split(pdbs), y.split(pdbs))]


def _optimizer_step(model, opt):
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return norm


def _step(model, task, opt, batches, autocast_ctx, no_sync, chol=None, *, annotate=False):
    step_loss = task.step_loss if chol is None else chol.capture()(task.step_loss)
    # no_sync must wrap both the forward and backward of each local microstep.
    for i, batch in enumerate(batches):
        local = no_sync and i + 1 < len(batches)
        with model.no_sync() if local else nullcontext():
            # Keep the normal timing path free of per-phase context managers.
            if annotate:
                with torch.cuda.nvtx.range("forward"), autocast_ctx:
                    loss = step_loss(model, batch) / len(batches)
                with torch.cuda.nvtx.range("backward"):
                    loss.backward()
            else:
                with autocast_ctx:
                    loss = step_loss(model, batch) / len(batches)
                loss.backward()
    if annotate:
        with torch.cuda.nvtx.range("optimizer"):
            return _optimizer_step(model, opt)
    return _optimizer_step(model, opt)


def _measure(args, cfg, model, opt, task, autocast_ctx, pdbs, accum, rank, world, device):
    batches = _shard_batches(pdbs, accum, args.seq, cfg.vocab_size, rank, world, device)
    finite = torch.ones((), dtype=torch.bool, device=device)
    torch.cuda.reset_peak_memory_stats(device)

    def run_steps(count, chol=None, annotate=False):
        for i in range(count):
            with torch.cuda.nvtx.range(f"update_{i + 1}") if annotate else nullcontext():
                norm = _step(model, task, opt, batches, autocast_ctx, args.no_sync, chol,
                             annotate=annotate)
                finite.logical_and_(torch.isfinite(norm))

    run_steps(args.warmup)
    torch.cuda.synchronize(device)
    warm_peak = torch.cuda.max_memory_allocated(device)
    if world > 1:
        dist.barrier()
    chol = CholStats() if getattr(cfg, "ska_chol_block_size", 0) else None
    torch.cuda.reset_peak_memory_stats(device)
    capture = getattr(args, "nsys", False)
    with torch.cuda.profiler.profile() if capture else nullcontext():
        start = time.perf_counter()
        run_steps(args.steps, chol, annotate=capture)
        torch.cuda.synchronize(device)
        duration = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    # Only reduce metrics after timing. Max duration accounts for slow ranks,
    # and memory maxima can legitimately come from different ranks.
    metrics = torch.tensor([duration, peak, reserved, warm_peak, 0.0], device=device, dtype=torch.float64)
    metrics[-1] = ~finite
    if world > 1:
        dist.all_reduce(metrics, op=dist.ReduceOp.MAX)
    duration, peak, reserved, warm_peak, failed = metrics.tolist()
    if failed:
        raise FloatingPointError("nonfinite gradient norm on at least one rank")
    if chol is not None:
        window = chol.flush(device, world > 1)
        if rank == 0:
            print(f"[ska-chol] timed pdbs={pdbs} {window.summary()}", flush=True)
    return duration / args.steps, peak / 2**30, reserved / 2**30, warm_peak / 2**30


def _model_config(args):
    from koopman_lm.config import build_config
    from experimentation.run.resolve import resolve_run_spec

    cfg = (resolve_run_spec(args.model_from_run).model if args.model_from_run
           else build_config(args.model_config))
    cfg = replace(cfg, max_seq_len=args.seq)
    if args.readout_block_size is not None:
        cfg = replace(cfg, ska_readout_block_size=args.readout_block_size)
    if args.chol_block_size is not None:
        cfg = replace(cfg, ska_chol_block_size=args.chol_block_size)
    if cfg.compute_precision not in ("bf16", "fp32"):
        raise ValueError("probe supports the pretraining launcher's bf16 and fp32 modes only")
    return cfg


def main(argv=None):
    from experimentation.training.repro import enable_determinism

    world = int(os.environ.get("WORLD_SIZE", 1))
    args = _parse_args(argv, world)
    cfg = _model_config(args)
    if not torch.cuda.is_available():
        raise RuntimeError("probe_pdbs requires CUDA")
    local_rank = int(os.environ["LOCAL_RANK"]) if world > 1 else 0
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if args.deterministic:
        enable_determinism(warn_only=True)
    else:
        torch.backends.cudnn.benchmark = True
    if world > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    torch.manual_seed(42 + rank)
    task = ShardTask()
    raw_model = task.build_model(cfg).to(device)
    model = raw_model
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            raw_model, device_ids=[local_rank],
            gradient_as_bucket_view=args.gradient_as_bucket_view)
    opt = torch.optim.AdamW(param_groups(raw_model, 0.1), lr=1e-5,
                            betas=(0.9, 0.95), weight_decay=0.1, fused=True)
    autocast_ctx, _ = amp_for(cfg, "cuda", enabled=cfg.compute_precision == "bf16")
    if rank == 0:
        props = torch.cuda.get_device_properties(device)
        print(f"{props.name} {props.total_memory / 2**30:.1f} GiB | world={world} "
              f"precision={cfg.compute_precision} seq={args.seq} "
              f"params={sum(p.numel() for p in raw_model.parameters()):,}")
        print(f"d_model={cfg.d_model} layers={cfg.n_layers} ska_rank={cfg.ska_rank} "
              f"ska_layers={len(cfg.ska_layer_indices)} backend={cfg.ska_backend} "
              f"readout_block_size={cfg.ska_readout_block_size} "
              f"chol_block_size={cfg.ska_chol_block_size}")
        print(f"no_sync={args.no_sync} gradient_as_bucket_view={args.gradient_as_bucket_view} "
              f"deterministic={args.deterministic} warmup={args.warmup} steps={args.steps}")
        print("Synthetic shard batches | max per-rank GiB | slowest rank timing", flush=True)
        print("pdbs  accum   global   alloc  reserved  warmup_peak   s/step    tok/s/GPU    tok/s total",
              flush=True)
    for pdbs, accum in args.plans:
        torch.cuda.empty_cache()
        try:
            dt, peak, reserved, warm = _measure(
                args, cfg, model, opt, task, autocast_ctx, pdbs, accum, rank, world, device)
        except torch.cuda.OutOfMemoryError:
            if world > 1:
                raise   # No more collectives, even in cleanup. Let torchrun stop the job.
            print(f"{pdbs:4d}  OOM", flush=True)
            break
        if rank == 0:
            tps = pdbs * accum * args.seq / dt
            print(f"{pdbs:4d} {accum:6d} {pdbs * accum * world:8d} {peak:7.2f} "
                  f"{reserved:9.2f} {warm:12.2f} {dt:8.4f} {tps:12,.0f} {tps * world:14,.0f}",
                  flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
